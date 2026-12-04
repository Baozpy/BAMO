#!/usr/bin/env python3
"""H10b-B2.3b: verify image-only decisions, deduplicate and audit coverage locally.
This script authorizes no inference, even if the coverage gate passes.
Keep the private role map and candidate-level audit on the custodian machine.
"""
import argparse, collections, hashlib, importlib.util, json, sys, tempfile, zipfile
from pathlib import Path

PACKET_SHA='401a1d20189e05ba7269e0970166d0c5b6867bf7043d856288df8a3dca25613d'
DECISIONS_SHA='4a73d34d888b5f2c80cf5efdba8163c671e900e1a63b454341bee3a75a231e6a'
SUMMARY_SHA='f058d5cc3cbaba6dbd0b2d479718e2db9058f92f5500c155e0b3f661b250d22a'
RUNNER_SHA='f5d19187aea099a47947a2dffa82b914b8e4e06012468f56f54557fa9d67fbcc'
FIELDS=('question','reference_answer','scoring_key','visual_detail')
CHECKS={'answerability','reference_correctness','scoring_key_validity','referent_clarity'}
GEN=Path('results/memgallery/h10b_visual_probes_v1')
OUT=Path('results/memgallery/h10b_visual_semantic_lock_v1')

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p): return sha(Path(p).read_bytes())
def canon(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def load(p,h=None):
    b=Path(p).read_bytes();require(h is None or sha(b)==h,f'Hash mismatch: {p}');return json.loads(b)
def save(p,x): Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def validate_packet(packet,decisions):
    require(digest(packet)==PACKET_SHA,'Packet hash mismatch')
    d=load(decisions,DECISIONS_SHA)
    require(d['protocol']=='bamo-h10b-semantic-review-decisions-v1' and d['packet_sha256']==PACKET_SHA,'Decision linkage mismatch')
    with zipfile.ZipFile(packet) as z:
        names=z.namelist();require(len(names)==len(set(names)),'Duplicate archive entries')
        m=json.loads(z.read('manifest.json'));require(set(m)==set(names)-{'manifest.json'} and len(m)==15,'Packet inventory mismatch')
        require(all(sha(z.read(n))==h for n,h in m.items()),'Packet member hash mismatch')
        require(m['review_items.json']==d['review_items_sha256'],'Review item hash mismatch')
        payload=json.loads(z.read('review_items.json'));require(payload['protocol']=='bamo-h10b-blind-semantic-review-v1','Unexpected packet protocol')
        items={x['review_id']:x for x in payload['items']}
        require(len(items)==len(payload['items'])==46,'Candidate count/identity mismatch')
        require(len({x['image_id'] for x in items.values()})==14,'Image count mismatch')
        for x in items.values():
            require(x['image_asset'] in m and x['image_id']=='im_'+sha(('image|'+m[x['image_asset']]).encode())[:20],'Image identity mismatch')
    ds={x['review_id']:x for x in d['decisions']}
    require(len(ds)==len(d['decisions'])==46 and set(ds)==set(items),'Decision inventory mismatch')
    groups=collections.defaultdict(set)
    for k,r in ds.items():
        require(r['image_id']==items[k]['image_id'] and r['verdict'] in {'pass','reject','uncertain'},'Decision identity/verdict mismatch')
        require(set(r['checks'])==CHECKS and set(r['checks'].values())<={'pass','fail','uncertain'} and r['reason'].strip(),'Invalid review dimensions')
        require((r['verdict']=='pass')==all(x=='pass' for x in r['checks'].values()),'Verdict/check mismatch')
        if r['proposition_group']: groups[r['proposition_group']].add(r['image_id'])
    require(all(len(x)==1 for x in groups.values()),'Cross-image group not allowed')
    return d,items,ds,m

def blind_bounds(ds):
    per=collections.defaultdict(set)
    for k,r in ds.items():
        per[r['image_id']]
        if r['verdict']=='pass': per[r['image_id']].add(r['proposition_group'] or k)
    counts={k:len(v) for k,v in sorted(per.items())}
    n=sum(counts.values());groups=sum(min(2,v) for v in counts.values());full=sum(v>=2 for v in counts.values())//2
    return dict(single_candidate_verdicts=dict(collections.Counter(r['verdict'] for r in ds.values())),unique_eligible_proposition_groups=n,per_blind_image_unique_groups=counts,covered_target_role_groups_upper_bound=groups,fully_covered_episodes_upper_bound=full,required_target_role_groups=23,required_fully_covered_episodes=5,gate_possible=(groups>=23 and full>=5))

def resolve(ds,mapping):
    require(set(mapping)==set(ds),'Role map candidate mismatch')
    grouped=collections.defaultdict(list)
    for k,r in ds.items():
        if r['verdict']=='pass': grouped[(r['image_id'],r['proposition_group'] or k)].append(k)
    keep=set();duplicate_of={}
    for ids in grouped.values():
        ids.sort(key=lambda k:(mapping[k]['role']!='support',mapping[k]['slot'],k))
        keep.add(ids[0]);duplicate_of.update({k:ids[0] for k in ids[1:]})
    return keep,duplicate_of

def self_test():
    ds={k:dict(image_id='i1',verdict=v,proposition_group=g) for k,v,g in [('a','pass','g'),('b','pass','g'),('c','pass',None),('d','uncertain',None)]}
    mapping={k:dict(role=r,slot=s) for k,r,s in [('a','heldout','p01'),('b','support','p02'),('c','heldout','p02'),('d','support','p01')]}
    keep,dup=resolve(ds,mapping);require(keep=={'b','c'} and dup=={'a':'b'},'Support-first dedup failed')
    require(blind_bounds(ds)['covered_target_role_groups_upper_bound']==2,'Bound wrong')
    ds['c']['verdict']='reject';require(blind_bounds(ds)['covered_target_role_groups_upper_bound']==1,'Reject handling wrong')
    print('H10b-B2.3b self-test passed: support-first dedup, uncertain exclusion, role-free upper bounds. No inference.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['self-test','blind-audit','lock']);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--packet',type=Path);p.add_argument('--decisions',type=Path,default=Path.home()/'Downloads/h10b_visual_semantic_review_decisions_v1.json');a=p.parse_args()
    if a.command=='self-test': self_test();return
    root=a.root.resolve();gen=root/GEN;packet=a.packet or gen/'blind_review_packet.zip'
    d,items,ds,pm=validate_packet(packet,a.decisions);bounds=blind_bounds(ds)
    if a.command=='blind-audit': print(json.dumps(bounds,indent=2));return
    out=root/OUT;require(not out.exists(),'Output already exists; preserve review lock')
    runner=root/'experiments/memgallery/h10/run_h10b_visual_probes.py';require(digest(runner)==RUNNER_SHA,'Runner hash mismatch')
    spec=importlib.util.spec_from_file_location('h10b_locked_generation_runner',runner);mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    pool,_,_,jobs,link=mod.inputs(root)
    summary=load(gen/'summary.json',SUMMARY_SHA);require(summary['inputs']==link and summary['status']=='generation_complete_review_pending' and summary['terminal_requests']==28 and summary['reward_calls']==0,'Generation checkpoint mismatch')
    expected_files={'plan.json','summary.json'}|{mod.record_path(gen,j).relative_to(gen).as_posix() for j in jobs}
    gm=load(gen/'generation_manifest.json');require(set(gm)==expected_files and all(digest(mod.safe(gen,n))==h for n,h in gm.items()),'Generation manifest mismatch')
    plan=load(gen/'plan.json');require(plan['inputs']==link and plan['authorized_reward_calls']==0,'Plan mismatch')
    private=load(gen/'custodian_review_map.json');require(private['protocol']=='bamo-h10b-blind-semantic-review-v1' and private['packet_sha256']==PACKET_SHA,'Custodian linkage mismatch')
    mapping=private['mapping'];require(set(mapping)==set(ds),'Mapping identity mismatch')
    require(private['record_hashes']=={j['job_id']:gm[mod.record_path(gen,j).relative_to(gen).as_posix()] for j in jobs},'Custodian record hashes mismatch')
    records=mod.records(gen,jobs);require(len(records)==28 and all(r['status']=='completed' for r in records),'Terminal record mismatch')
    candidates={}
    for r in records:
        j=r['job'];require(mod.process_response(r['response'])[2]==r['slots'],'Record structural recheck mismatch')
        for x in r['slots']:
            if x['status']=='structural_accept': candidates[j['job_id'],x['slot']]=(j,x['candidate'])
    require(len(candidates)==46,'Structural candidate count mismatch')
    seen=set()
    for k,v in mapping.items():
        pair=(v['job_id'],v['slot']);require(pair in candidates and pair not in seen,'Invalid or duplicate mapped candidate');seen.add(pair)
        j,c=candidates[pair];require(all(v[f]==j[f] for f in ('job_id','episode_alias','image_id','role')),'Role map metadata mismatch')
        require(v['candidate_sha256']==sha(canon(c)) and all(items[k][f]==c[f] for f in FIELDS),'Candidate payload mismatch')
        require(pm[items[k]['image_asset']]==j['original_sha256'],'Original image mismatch')
    require(seen==set(candidates),'Incomplete mapping')
    keep,duplicates=resolve(ds,mapping)
    covered={(mapping[k]['episode_alias'],mapping[k]['image_id'],mapping[k]['role']) for k in keep}
    full=[ep for ep in sorted({j['episode_alias'] for j in jobs}) if all((ep,i,r) in covered for i in ('i001','i002') for r in ('support','heldout'))]
    by_role=dict(collections.Counter(mapping[k]['role'] for k in keep));by_ep={ep:sum(x[0]==ep for x in covered) for ep in sorted({j['episode_alias'] for j in jobs})}
    require(len(keep)==bounds['unique_eligible_proposition_groups'] and len(covered)<=bounds['covered_target_role_groups_upper_bound'] and len(full)<=bounds['fully_covered_episodes_upper_bound'],'Coverage bound violation')
    gate=len(covered)>=23 and len(full)>=5
    result=dict(protocol='bamo-h10b-visual-semantic-lock-v1',status='semantic_gate_passed_reward_plan_pending' if gate else 'semantic_coverage_gate_failed',packet_sha256=PACKET_SHA,decisions_sha256=DECISIONS_SHA,generation_summary_sha256=SUMMARY_SHA,generation_manifest_sha256=digest(gen/'generation_manifest.json'),custodian_map_sha256=digest(gen/'custodian_review_map.json'),blind_audit=bounds,semantic_accept_before_dedup=sum(x['verdict']=='pass' for x in ds.values()),semantic_reject=sum(x['verdict']=='reject' for x in ds.values()),semantic_uncertain=sum(x['verdict']=='uncertain' for x in ds.values()),dedup_excluded=len(duplicates),retained_probes=len(keep),retained_by_role=by_role,covered_target_role_groups=len(covered),fully_covered_episodes=len(full),covered_groups_by_episode=by_ep,full_episode_aliases=full,gate_passed=gate,requested_slots=56,structural_reject=10,model_calls=0,reward_calls_authorized=0,target_qa_fields_used=0,validation_test_dialogue_files_opened=0,context_certified=False,scope='Single model-assisted review; role mapping accessed only by local custodian lock, no reward acquisition or transfer claim. No replacement or edits; all selected episodes included in coverage accounting.')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'lock';stage.mkdir()
        save(stage/'review_decisions.json',d)
        save(stage/'private_candidate_audit.json',[dict(**ds[k],**{'local_identity':mapping[k]},retained=k in keep,duplicate_of=duplicates.get(k)) for k in sorted(ds)])
        save(stage/'summary.json',result);save(stage/'manifest.json',{f.name:digest(f) for f in sorted(stage.iterdir())});stage.rename(out)
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
