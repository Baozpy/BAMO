#!/usr/bin/env python3
"""H8e.1: ingest fixed blind review, verify provenance, unblind method diagnostics.
No inference, target QA access, or change to original artifacts.
"""
import argparse, collections, itertools, json, tempfile, zipfile
from fractions import Fraction
from pathlib import Path
import export_h8_semantic_review as ex
import run_h8_probe_generation as gen

PROTOCOL='bamo-h8-semantic-lock-v1'
EXPORT_SHA='fbffc90262ac18e9062d552b0f9b18507398a16a7b3bd3c0669175bcb9c0bf37'
ARCHIVE_SHA='9994f318219b88761f0f6e4155e49841ce717816f849907ccde1bd6cb31580fc'
PACKET_ID='ad427843ef23a97352ab7492a3f58b2be09e34771a835130e58cf5ceebe2b223'
DECISION_SHA='1a0243a1e62db8aadc0ea8a2773c21be94b86a51794b1ba951692e15c57ea513'
require,sha,digest,load,dump,canonical=gen.require,gen.sha,gen.digest,gen.load,gen.dump,gen.canonical
EPISODES=[f'h8ep{i:02d}' for i in range(1,6)]

def review_inputs(archive,decisions):
    require(digest(archive)==ARCHIVE_SHA,'Original review ZIP hash mismatch')
    require(digest(decisions)==DECISION_SHA,'Fixed review decision hash mismatch')
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None,'Corrupted ZIP')
        p=gen.parse(z.read('review_packet.json'))
        assets={i['asset']:i for h in p['histories'] for i in h['images']}
        require(len(z.namelist())==len(set(z.namelist()))==12 and set(z.namelist())==set(assets)|{'review_packet.json'},'ZIP inventory mismatch')
        require(len(assets)==11,'Image count mismatch')
        for n,i in assets.items():
            b=z.read(n);require(sha(b)==i['sha256'] and len(b)==i['bytes'],'Image integrity mismatch')
    require(p['protocol']==ex.PROTOCOL and p['criteria']==ex.CRITERIA and p['instructions']==ex.INSTRUCTIONS,'Review protocol mismatch')
    require(p['packet_id']==PACKET_ID==sha(canonical({k:v for k,v in p.items() if k!='packet_id'})),'Packet ID mismatch')
    require([h['episode_alias'] for h in p['histories']]==EPISODES and sum(len(h['rounds']) for h in p['histories'])==76,'History inventory mismatch')
    return p,load(decisions)

def verify_decisions(p,d):
    require(set(d)=={'protocol','packet_id','reviewer','completed','rows','duplicate_clusters','rubrics'},'Decision fields mismatch')
    require(d['protocol']==p['protocol'] and d['packet_id']==p['packet_id'] and d['completed'] is True and d['reviewer']=='chatgpt_model_assisted_single_reviewer','Decision identity mismatch')
    ids=[r['review_id'] for r in p['records']];require(ids==[f'B{i:03d}' for i in range(1,95)],'Review ID inventory mismatch')
    by={r['review_id']:r for r in p['records']};rows={r['review_id']:r for r in d['rows']};rubrics={r['review_id']:r for r in d['rubrics']}
    require(len(d['rows'])==len(rows)==94 and set(rows)==set(by),'Review coverage mismatch')
    passed=set();seen={}
    for i,r in rows.items():
        require(set(r)=={'review_id','judgments','notes'} and isinstance(r['notes'],str) and r['notes'].strip(),'Malformed review row')
        j=r['judgments'];require(set(j)==set(ex.CRITERIA) and set(j.values())<={'yes','no','uncertain'},'Malformed judgments')
        if all(v=='yes' for v in j.values()):passed.add(i)
        key=canonical({k:v for k,v in by[i].items() if k!='review_id'})
        require(key not in seen or seen[key]==j,'Exact duplicate review conflict');seen[key]=j
    require(len(passed)==70 and set(rubrics)==passed and len(d['rubrics'])==70,'Rubric inventory mismatch')
    group={i:i for i in passed};used=set();sameqa={}
    for i,r in rubrics.items():
        require(set(r)=={'review_id','rubric_type','rubric'} and r['rubric_type'] in ('atomic','content'),'Rubric schema mismatch')
        require(set(r['rubric'])=={'criterion_1','criterion_2'} and all(isinstance(v,str) and v.strip() for v in r['rubric'].values()),'Malformed rubric')
        b=by[i];k=canonical([b['episode_alias'],b['question'],b['reference_answer']]);v=canonical([r['rubric_type'],r['rubric']]);require(k not in sameqa or sameqa[k]==v,'Identical question/reference rubric conflict');sameqa[k]=v
    for c in d['duplicate_clusters']:
        require(isinstance(c,list) and len(c)>=2 and len(set(c))==len(c) and set(c)<=passed and not used.intersection(c),'Invalid semantic cluster')
        require(len({by[i]['episode_alias'] for i in c})==1,'Cross-episode cluster')
        require(len({canonical([rubrics[i]['rubric_type'],rubrics[i]['rubric']]) for i in c})==1,'Cluster rubric mismatch')
        used.update(c)
        for i in c:group[i]=min(c)
    require(len(set(group.values()))==45 and len(d['duplicate_clusters'])==17,'Semantic cluster count mismatch')
    return by,rows,rubrics,group

def exact_groups(locked):
    # Question and score identity; same episode implies same allocation prefixes/images.
    # Future runner must also verify full rendered request bytes before sharing responses.
    by={}
    for r in locked:
        k=sha(canonical([r['episode_alias'],r['question'],r['reference_answer'],r['rubric_type'],r['rubric']]))
        by.setdefault(k,[]).append(r['review_id'])
    return [dict(query_key=k,review_ids=sorted(v)) for k,v in sorted(by.items())]

def representatives(locked):
    seen={}
    for r in sorted(locked,key=lambda x:x['review_id']):
        seen.setdefault((r['episode_alias'],r['method'],r['semantic_cluster']),r)
    return list(seen.values())

def coverage(arms,candidates,weights,rows):
    ix={a['arm_id']:i for i,a in enumerate(arms)};by={c['candidate_id']:c for c in candidates}
    require(sum(ex.f(w['weight']) for w in weights)==1,'Weight mass mismatch')
    covered=[w for w in weights if any(by[r['candidate_id']]['availability'][ix[w['a']]]!=by[r['candidate_id']]['availability'][ix[w['b']]] for r in rows)]
    value=sum((ex.f(w['weight']) for w in covered),Fraction())
    return dict(weighted=float(value),exact=dict(numerator=value.numerator,denominator=value.denominator),all_pairs=len(covered),positive_pairs=sum(ex.f(w['weight'])>0 for w in covered))

def run(a):
    require(digest(Path(ex.__file__))==EXPORT_SHA and digest(Path(gen.__file__))==ex.GEN_SHA,'Dependency changed')
    p,d=review_inputs(a.archive,a.decisions);by,rows,rubrics,group=verify_decisions(p,d)
    items=gen.validate(a.pool,a.selection)
    gs,slots,probes,context=ex.audit(a.pool,a.selection,a.generation,items,ex.SUMMARY_SHA)
    rebuilt,mapping,assets=ex.public_packet(a.pool,probes)
    require(rebuilt==p,'Local raw generation does not recreate reviewed packet')
    rs=load(a.review/'summary.json')
    require(rs['protocol']==ex.PROTOCOL and rs['packet_id']==PACKET_ID and rs['archive_sha256']==ARCHIVE_SHA and rs['generation_summary_sha256']==ex.SUMMARY_SHA and rs['script_sha256']==EXPORT_SHA,'Review export linkage mismatch')
    require(load(a.review/'review_packet.json')==p and load(a.review/'private_mapping.json')==dict(packet_id=PACKET_ID,mapping=mapping),'Review or private mapping mismatch')
    require(digest(a.review/'private_mapping.json')==rs['private_mapping_sha256'] and digest(a.review/'private_structural_diagnostics.json')==rs['private_diagnostics_sha256'],'Private file hash mismatch')
    diagnostic=ex.diagnostics(a.pool,slots);require(load(a.review/'private_structural_diagnostics.json')==diagnostic,'Structural diagnostics mismatch')
    mp={r['review_id']:r for r in mapping};require(len(mp)==94 and set(mp)==set(by),'Mapping inventory mismatch')
    locked=[];audit=[]
    for i in sorted(by):
        b=by[i];m=mp[i];r=rows[i]
        passed=i in rubrics
        entry={**b,**m,'semantic_pass':passed,'judgments':r['judgments'],'notes':r['notes']}
        require(entry['episode']==entry['episode_alias'],'Episode mapping mismatch')
        audit.append(entry)
        if passed:
            locked.append({**entry,**rubrics[i],'semantic_cluster':group[i]})
    unique=representatives(locked);shared=exact_groups(locked);lookup={r['review_id']:r for r in locked}
    arms_by={e:load(a.pool/e/'allocations.json') for e in EPISODES}
    ledger=load(a.generation/'call_ledger.json');result=[]
    for e,m in itertools.product(EPISODES,gen.METHODS):
        c=load(a.pool/e/'candidate_evidence.json');w=load(a.pool/e/'pair_weights.json');arms=arms_by[e]
        sr=[r for r in slots if r['episode']==e and r['method']==m]
        passed=[r for r in locked if r['episode']==e and r['method']==m]
        uniq=[r for r in unique if r['episode']==e and r['method']==m]
        accepted=[r for r in sr if r['status']=='structural_accept']
        require(len(sr)==6,'Method slot quota mismatch')
        l=[r for r in ledger if r['episode']==e and r['method']==m];require(len(l)==1,'Ledger row mismatch');l=l[0]
        result.append(dict(episode=e,method=m,requested=6,accepted=len(accepted),semantic_pass=len(passed),unique_semantic=len(uniq),by_kind={k:dict(requested=sum(r['kind']==k for r in sr),accepted=sum(r['kind']==k for r in accepted),semantic_pass=sum(r['kind']==k for r in passed)) for k in sorted(set(gen.KINDS))},reject_reasons=dict(collections.Counter(r['reason'] for r in sr if r['status']=='structural_reject')),abstain=sum(r['status']=='abstain' for r in sr),accepted_coverage=coverage(arms,c,w,accepted),validated_coverage=coverage(arms,c,w,passed),unique_representative_coverage=coverage(arms,c,w,uniq),tokens=l['prompt_tokens']+l['generated_tokens'],seconds=l['seconds']))
    macro={}
    for m in gen.METHODS:
        l=[r for r in result if r['method']==m];n=sum(r['semantic_pass'] for r in l);ac=sum(r['accepted'] for r in l);u=sum(r['unique_semantic'] for r in l);tokens=sum(r['tokens'] for r in l)
        macro[m]=dict(requested=30,accepted=ac,semantic_pass=n,unique_semantic=u,conditional_semantic_pass=n/ac if ac else None,end_to_end_yield=n/30,unique_yield=u/30,accepted_coverage=sum(r['accepted_coverage']['weighted'] for r in l)/5,validated_coverage=sum(r['validated_coverage']['weighted'] for r in l)/5,unique_representative_coverage=sum(r['unique_representative_coverage']['weighted'] for r in l)/5,tokens=tokens,seconds=sum(r['seconds'] for r in l),tokens_per_valid_probe=tokens/n if n else None)
    logical=sum(len(arms_by[r['episode_alias']]) for r in locked);physical=sum(len(arms_by[lookup[g['review_ids'][0]]['episode_alias']]) for g in shared)
    require((len(locked),len(shared),logical,physical)==(70,62,1014,898),'Reward plan inventory mismatch')
    require(not a.output.exists(),'Output already exists; preserve existing lock')
    a.output.mkdir(parents=True)
    dump(a.output/'locked_probes.json',locked);dump(a.output/'semantic_audit.json',audit);dump(a.output/'method_episode.json',result);dump(a.output/'unique_method_probes.json',unique);dump(a.output/'exact_query_groups.json',shared);dump(a.output/'review_decisions.json',d)
    manifest=gen.inventory(a.output);dump(a.output/'manifest.json',manifest)
    summary=dict(protocol=PROTOCOL,status='semantic_review_locked_reward_plan_pending',scope='post-H7 exploratory original-train; method-label-blinded single reviewer; no new model calls; no target QA/test access',script_sha256=digest(Path(__file__)),export_sha256=EXPORT_SHA,archive_sha256=ARCHIVE_SHA,packet_id=PACKET_ID,decisions_sha256=DECISION_SHA,input_manifest_sha256=gen.H8B_MANIFEST,generation_summary_sha256=ex.SUMMARY_SHA,review_records=94,judgments=564,semantic_pass=70,semantic_fail=24,unique_propositions=45,duplicate_clusters=17,unique_within_method=len(unique),method_macro=macro,logical_reward_cells=logical,exact_query_groups=len(shared),prospective_shared_reward_calls=physical,sharing_note='Pending byte-for-byte rendered request verification. Semantic paraphrases are not shared inference. All accepted method attributions retained; representative chosen by lowest blind ID for within-method unique metrics only.',context=context,manifest_sha256=digest(a.output/'manifest.json'),manifest_files=len(manifest),model_calls=0,target_qa_fields_used=0,validation_test_dialogue_files_opened=0)
    dump(a.output/'summary.json',summary);print(json.dumps(summary,indent=2))

def self_test(a):
    p,d=review_inputs(a.archive,a.decisions);by,rows,rubrics,group=verify_decisions(p,d)
    locked=[{**by[i],**rubrics[i],'semantic_cluster':group[i],'method':'mock'} for i in sorted(rubrics)]
    require(len(exact_groups(locked))==62 and len(representatives(locked))==45,'Dedup tests failed')
    arms=[dict(arm_id='A0'),dict(arm_id='A1')];c=[dict(candidate_id='r001',availability=[0,1])];w=[dict(a='A0',b='A1',weight=dict(numerator=1,denominator=1))]
    require(coverage(arms,c,w,[])['weighted']==0 and coverage(arms,c,w,[dict(candidate_id='r001')])['weighted']==1,'Coverage test failed')
    bad=json.loads(json.dumps(d));bad['rows'].pop()
    try:verify_decisions(p,bad)
    except ValueError:pass
    else:raise AssertionError('Missing review not rejected')
    print('H8 semantic lock self-test passed: actual blind packet, 94 judgments sets, 70 rubrics, 45 propositions, 62 exact groups; synthetic coverage and missing-row rejection. No inference. Local provenance not yet checked.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--archive',type=Path,default=Path.home()/'Downloads/bamo_h8_blind_semantic_review_v1.zip');p.add_argument('--decisions',type=Path,default=Path.home()/'Downloads/h8_semantic_review_decisions_v1.json');p.add_argument('--pool',type=Path,default=Path('results/memgallery/h8_allocation_evidence_v1'));p.add_argument('--selection',type=Path,default=Path('results/memgallery/h8_evidence_selection_v1'));p.add_argument('--generation',type=Path,default=Path('results/memgallery/h8_probe_generation_v1'));p.add_argument('--review',type=Path,default=Path('results/memgallery/h8_semantic_review_v1'));p.add_argument('--output',type=Path,default=Path('results/memgallery/h8_semantic_lock_v1'));a=p.parse_args()
    if a.self_test:self_test(a)
    else:run(a)
if __name__=='__main__':main()
