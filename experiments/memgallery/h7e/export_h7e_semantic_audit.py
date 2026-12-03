#!/usr/bin/env python3
"""H7e.2 export: only the 12 locked candidate QA values, with review evidence.
Run beside the unchanged H7e inventory script. No inference or reward access by reviewer.
Original target wording is retained; normalization/rubrics belong to subsequent audit.
"""
import argparse, json, tempfile, zipfile
from pathlib import Path
import inventory_h7e_targets as inv

INVENTORY_SHA = '52f572b89dd5ee3d559e4a1df0a39e9ad8a901ecd86ce87fdbf0a4f95062b7a6'
INVENTORY_SCRIPT_SHA = 'e3e6bb0584d563fa9c975cbe4f945826b7cab98c8fd2818eb547b4ad9561e688'
GENERATION_SHA = 'ede6a707d55093844641fc4dd172f0c70ba18709434280c0bdfbf5043e6d7596'
GEN_PREFIX = 'results/memgallery/history_evaluation_probes_v1/'
COUNTS = [2,1,1,3,4,1]

def bytes_json(x):
    return (json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode('utf-8')

def review_context(e,o,h,probes):
    ep=e['episode_alias']; rounds=o['history']; memories=o['memories']
    rmap={r['round']:f'r{i:03d}' for i,r in enumerate(rounds,1)}
    imap={m['image_id']:f'i{i:03d}' for i,m in enumerate(memories,1)}
    inv.require(len(rmap)==len(rounds) and len(imap)==len(memories),'Duplicate alias source')
    expected=[dict(round_id=rmap[r['round']],user=r['user'],assistant=r['assistant'],image_ids=[imap[x] for x in r['image_ids']]) for r in rounds]
    inv.require(h['episode_alias']==ep and h['rounds']==expected,'Original history mismatch')
    inv.require([x['image_id'] for x in h['images']]==list(imap.values()),'Image aliases mismatch')
    for m,img in zip(memories,h['images']):
        inv.require(img['round_ids']==[rmap[r] for r in m['rounds']] and img['asset'] and img['sha256'],'Image mapping mismatch')
    return dict(episode_alias=ep,round_alias_map=rmap,image_alias_map=imap,rounds=h['rounds'],original_images=h['images'],proxy_probes=[{k:p[k] for k in ('probe_id','question','reference_answer','rubric','rubric_type')} for p in probes])

def candidate_record(row,q,context,i):
    # Only called after all structural inventory and hash checks have passed.
    raw_q=q.get('question'); raw_a=q.get('answer')
    valid=all(isinstance(x,str) and x.strip() for x in (raw_q,raw_a))
    return dict(target_id=f'T{i:03d}',**row,question=raw_q if isinstance(raw_q,str) else None,reference_answer=raw_a if isinstance(raw_a,str) else None,text_valid=bool(valid),clue_aliases=[context['round_alias_map'][r] for r in row['clue_rounds']])

def source_contexts(archive,generation,protocol,obs):
    inv.require(inv.sha(generation.read_bytes())==GENERATION_SHA,'Generation archive mismatch')
    inv.require(inv.sha(archive.read_bytes())==protocol['oracle_archive_sha256'],'Oracle archive mismatch')
    with zipfile.ZipFile(generation) as g,zipfile.ZipFile(archive) as z:
        lock=json.loads(g.read(GEN_PREFIX+'input_lock.json'))
        inv.require(lock['cohort_sha256']==protocol['cohort_sha256'],'History input cohort mismatch')
        for name,digest in lock['files'].items():
            inv.require(inv.sha(g.read(GEN_PREFIX+'input/'+name))==digest,'History input hash mismatch: '+name)
        hs=json.loads(g.read(GEN_PREFIX+'input/histories.json')); by={h['episode_alias']:h for h in hs}
        contexts={}
        for e in protocol['selected_episodes']:
            ep=e['episode_alias']; h=by[ep]
            probes=json.loads(z.read(f'pool/{ep}/probes.json'))
            for img in h['images']:
                b=g.read(GEN_PREFIX+'input/'+img['asset']); inv.require(inv.sha(b)==img['sha256'] and len(b)==img['bytes'],'Image bytes mismatch')
            contexts[ep]=review_context(e,obs[e['episode_id']],h,probes)
    inv.require(sum(len(c['proxy_probes']) for c in contexts.values())==50,'Proxy count mismatch')
    return contexts

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('.'))
    ap.add_argument('--cohort',type=Path,default=Path('results/memgallery/history_evaluation_cohort_v2'))
    ap.add_argument('--local-summary',type=Path,default=Path('results/memgallery/h7d_cross_episode_v1/summary.json'))
    ap.add_argument('--split-lock',type=Path,default=Path('results/memgallery/structural_audit/scenario_split.json'))
    ap.add_argument('--inventory',type=Path,default=Path('results/memgallery/h7e_target_inventory_v1'))
    ap.add_argument('--archive',type=Path,default=Path.home()/'Downloads/bamo_h7_final_oracle_audit_v1.zip')
    ap.add_argument('--generation',type=Path,default=Path.home()/'Downloads/bamo_h7_history_probes_v1.zip')
    ap.add_argument('--output',type=Path,default=Path('results/memgallery/h7e_target_semantic_audit_v1'))
    ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test:
        inv.selftest()
        class Protected(dict):
            def get(self,k,*args):
                if k in ('question','answer'): raise AssertionError('Noncandidate text accessed')
                return super().get(k,*args)
        e=dict(episode_alias='ep01',episode_id='S::D1',scenario='S',session_id='D1',rounds=1)
        o=dict(history=[dict(round='D1:R1',user='u',assistant='a',image_ids=[])],memories=[])
        h=dict(episode_alias='ep01',rounds=[dict(round_id='r001',user='u',assistant='a',image_ids=[])],images=[])
        q=dict(session_id=['D1'],clue=['D1:R1'],point='X',question='Q?',answer='A')
        doc={'multi_session_dialogues':[dict(session_id='D1',dialogues=[dict(round='D1:R1',user='u',assistant='a')])],'human-annotated QAs':[Protected(q,point='AR'),q]}
        rows,_=inv.inventory(doc,e,o); assert len(rows)==1 and rows[0]['source_qa_index']==1
        c=review_context(e,o,h,[]); r=candidate_record(rows[0],doc['human-annotated QAs'][1],c,1)
        assert r['question']=='Q?' and r['reference_answer']=='A' and r['clue_aliases']==['r001'] and r['text_valid']
        assert not candidate_record(rows[0],dict(q,answer=''),c,1)['text_valid']
        print('Export self-test passed: candidate-only text, exact aliases, invalid text retained; no model calls.');return
    root=a.root.resolve(); out=root/a.output
    inv.require(not out.exists(),'Output already exists; preserve audit packet')
    inv.require(inv.sha(Path(inv.__file__).read_bytes())==INVENTORY_SCRIPT_SHA,'Inventory script changed')
    s=inv.load(root/a.inventory/'summary.json',INVENTORY_SHA)
    p,cohort,obs=inv.inputs(root/a.cohort,root/a.local_summary,a.archive)
    for k in ('decision_lock_sha256','cohort_sha256','matrix_sha256','split_sha256','source_hashes'): inv.require(s[k]==p[k],'Inventory lock mismatch: '+k)
    inv.require(s['protocol_sha256']==inv.PROTOCOL_SHA and s['script_sha256']==INVENTORY_SCRIPT_SHA and s['status']=='structural_inventory_locked' and s['target_question_answer_values_accessed'] is False,'Invalid inventory state')
    inv.require(inv.sha((root/a.local_summary).read_bytes())==s['local_h7d_summary_sha256'],'Local H7d summary changed')
    locked=inv.load(root/a.inventory/'candidates.json',s['candidates_sha256'])
    split=inv.load(root/a.split_lock,p['split_sha256']); docs={}
    for scenario in sorted({e['scenario'] for e in p['selected_episodes']}):
        name=scenario+'.json'; digest=p['source_hashes'][name]
        inv.require(split['membership'][scenario]=='train' and Path(scenario).name==scenario and split['hashes'][name]==digest,'Source split mismatch')
        docs[scenario]=inv.load(root/'data/memgallery/data/dialog'/name,digest)
    rows=[]; by=[]
    for e in p['selected_episodes']:
        rr,ss=inv.inventory(docs[e['scenario']],e,obs[e['episode_id']]);rows.extend(rr);by.append(ss)
    inv.require(rows==locked and inv.sha(bytes_json(rows))==s['candidates_sha256'] and by==s['by_episode'],'Rebuilt inventory differs')
    inv.require(len(rows)==12 and [x['structural_candidates'] for x in by]==COUNTS,'Candidate count mismatch')
    contexts=source_contexts(a.archive,a.generation,p,obs)
    targets=[]
    for i,row in enumerate(rows,1):
        e=next(e for e in p['selected_episodes'] if e['episode_alias']==row['episode_alias'])
        q=docs[e['scenario']]['human-annotated QAs'][row['source_qa_index']]
        targets.append(candidate_record(row,q,contexts[row['episode_alias']],i))
    packet=dict(protocol=p['protocol'],stage='target_semantic_review_pending',source_locks=dict(inventory_summary_sha256=INVENTORY_SHA,candidates_sha256=s['candidates_sha256'],protocol_sha256=inv.PROTOCOL_SHA,decision_lock_sha256=p['decision_lock_sha256'],cohort_sha256=p['cohort_sha256'],oracle_archive_sha256=p['oracle_archive_sha256'],generation_archive_sha256=GENERATION_SHA,source_hashes=p['source_hashes']),review_rules=p['semantic_audit'],contexts=list(contexts.values()),targets=targets,model_calls=0)
    packet['packet_id']=inv.sha(inv.canon(packet))
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage=Path(temp)/'packet';stage.mkdir();inv.dump(stage/'target_review_packet.json',packet)
        inv.dump(stage/'summary.json',dict(status='target_semantic_review_pending',packet_id=packet['packet_id'],packet_sha256=inv.sha((stage/'target_review_packet.json').read_bytes()),targets=12,valid_text=sum(t['text_valid'] for t in targets),proxy_probes=50,model_calls=0,script_sha256=inv.sha(Path(__file__).read_bytes())))
        stage.rename(out)
    print(f'Saved {out}/target_review_packet.json; 12 candidates; no inference. Upload packet for semantic review.')

if __name__=='__main__':main()
