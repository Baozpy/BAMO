#!/usr/bin/env python3
"""Lock reviewed H7e target QA and build inference inputs, without model calls.
Run next to the unchanged H7e protocol files. No target rewards are read.
"""
import argparse, hashlib, json, tempfile, zipfile
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
DECISIONS_SHA='a0931cccaea41fa9d4884cbddf45536c4a3176ea5c3e528507c2dfe6be5c3789'
PACKET_SHA='2b6b7535f2913505467f4a8ae4ac931770633680c4297a61fca48ad40e5f8fea'
PACKET_ID='8a1cc1ec3678bfefd70b0cb6dc5924581e16589adebeb2add66064090b3baef5'
PROTOCOL_SHA='a5db21a07832ef4254fbda13ff5aa6c7845c4a78672dec762c0867e4db2ab632'
INVENTORY_SHA='52f572b89dd5ee3d559e4a1df0a39e9ad8a901ecd86ce87fdbf0a4f95062b7a6'
GEN_PREFIX='results/memgallery/history_evaluation_probes_v1/input/'
META_KEYS=('episode_alias','episode_id','source_qa_index','query_id','point','clue_rounds')
CHECKS=('question_valid','reference_correct','session_grounded','evidence_sufficient','alias_compatible')
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def pretty(x):return (json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode()
def load(p,h=None):
    b=p.read_bytes();require(h is None or sha(b)==h,f'Hash mismatch: {p}');return json.loads(b)
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(pretty(x))

def build(a,out):
    p=load(a.packet,PACKET_SHA);protocol=load(a.protocol,PROTOCOL_SHA);s=load(a.inventory_summary,INVENTORY_SHA);d=load(a.decisions,DECISIONS_SHA)
    require(p['packet_id']==PACKET_ID==sha(canon({k:v for k,v in p.items() if k!='packet_id'})),'Packet identity mismatch')
    require(d['packet_id']==PACKET_ID and d['protocol']==p['protocol']==protocol['protocol'] and d['reviewer']=='chatgpt_model_assisted_single_reviewer','Review mismatch')
    require(p['review_rules']==protocol['semantic_audit'],'Review rule mismatch')
    require(sha(a.prequery_decisions.read_bytes())==protocol['decision_lock_sha256'],'Pre-query decision lock changed')
    locks=p['source_locks']
    for k in ('cohort_sha256','decision_lock_sha256','oracle_archive_sha256','source_hashes'):require(locks[k]==protocol[k],f'Lock mismatch: {k}')
    require(locks['protocol_sha256']==PROTOCOL_SHA and locks['inventory_summary_sha256']==INVENTORY_SHA and locks['candidates_sha256']==s['candidates_sha256'],'Inventory lock mismatch')
    meta=[{k:t[k] for k in META_KEYS} for t in p['targets']]
    require(sha(pretty(meta))==s['candidates_sha256'],'Candidate metadata changed')
    if a.inventory_candidates is not None:require(load(a.inventory_candidates,s['candidates_sha256'])==meta,'Local inventory differs')
    require(sha(a.archive.read_bytes())==locks['oracle_archive_sha256'],'Oracle archive hash mismatch')
    require(sha(a.generation.read_bytes())==locks['generation_archive_sha256'],'Generation archive hash mismatch')
    require(len(p['targets'])==12 and [t['target_id'] for t in p['targets']]==[f'T{i:03}' for i in range(1,13)],'Target identity mismatch')
    require([r['target_id'] for r in d['rows']]==[t['target_id'] for t in p['targets']],'Decision inventory mismatch')
    ctx={c['episode_alias']:c for c in p['contexts']};require(len(ctx)==6,'Context count mismatch')
    approved=[];audit=[];by={e['episode_alias']:dict(episode_id=e['episode_id'],scenario=e['scenario'],novel=0,overlap=0,invalid=0,uncertain=0,novel_cells=0,overlap_cells=0) for e in protocol['selected_episodes']}
    with zipfile.ZipFile(a.archive) as z,zipfile.ZipFile(a.generation) as g:
        histories={h['episode_alias']:h for h in json.loads(g.read(GEN_PREFIX+'histories.json'))}
        configs={};arms={};prefix={};image_bytes={}
        pool_summary=json.loads(z.read('pool/summary.json'))
        for ep,c in ctx.items():
            h=histories[ep];require(c['rounds']==h['rounds'] and c['original_images']==h['images'],'History mismatch: '+ep)
            for i in h['images']:
                b=g.read(GEN_PREFIX+i['asset']);require(len(b)==i['bytes'] and sha(b)==i['sha256'],'Original image mismatch')
            base='pool/'+ep+'/';cb=z.read(base+'config.json');conf=json.loads(cb);configs[ep]=sha(cb)
            require(configs[ep]==next(x['config_sha256'] for x in pool_summary['episodes'] if x['episode_alias']==ep),'Pool config mismatch')
            require(conf['model']==protocol['answer_model']['name'] and conf['model_digest']==protocol['answer_model']['digest'] and conf['think'] is False and conf['options']=={k:protocol['answer_model'][k] for k in ('num_ctx','num_predict','seed','temperature')},'Model contract mismatch')
            for name,digest in conf['files'].items():require(sha(z.read(base+name))==digest,'Original pool file changed: '+name)
            qq=json.loads(z.read(base+'probes.json'));require(c['proxy_probes']==[{k:r[k] for k in ('probe_id','question','reference_answer','rubric','rubric_type')} for r in qq],'Proxy lock mismatch')
            aa=json.loads(z.read(base+'allocations.json'));arms[ep]=aa
            for arm in aa:
                aid=arm['arm_id'];texts=[]
                for q in qq:
                    b=z.read(base+f'prompts/{aid}_{q["probe_id"]}.txt');suffix=('\n\nEvaluation question: '+q['question']+'\nAnswer:').encode();require(b.endswith(suffix),'Unexpected original prompt suffix');texts.append(b[:-len(suffix)])
                require(all(x==texts[0] for x in texts),'Prefix depends on proxy question');prefix[ep,aid]=texts[0]
                for ih in arm['image_hashes']:
                    b=z.read(base+'images/'+ih+'.jpg');require(sha(b)==ih,'Image blob hash mismatch');image_bytes[ih]=b
        for t,r in zip(p['targets'],d['rows']):
            ep=t['episode_alias'];c=ctx[ep];tid=t['target_id'];require(t['text_valid'] and t['episode_id']==by[ep]['episode_id'],'Invalid target metadata')
            require(t['clue_aliases']==[c['round_alias_map'][x] for x in t['clue_rounds']],'Clue mapping mismatch')
            require(set(r['checks'])==set(CHECKS) and set(r['checks'].values())<={'yes','no','uncertain'},'Invalid audit judgments')
            status=r['status'];require(status in ('novel','overlap','invalid','uncertain'),'Unknown review status')
            require(isinstance(r['notes'],str) and r['notes'].strip(),'Missing reason')
            require(set(r['related_proxy_ids'])<={q['probe_id'] for q in c['proxy_probes']},'Wrong related proxy IDs')
            valid=all(v=='yes' for v in r['checks'].values());require(valid==(status in ('novel','overlap')),'Approval/check mismatch')
            by[ep][status]+=1;audit.append(dict(**t,review=r))
            if not valid:
                require(r['rubric'] is None and r['rubric_type'] is None and r['normalized_reference'] is None,'Excluded target rubric present');continue
            require(r['rubric_type'] in ('atomic','content') and set(r['rubric'])=={'criterion_1','criterion_2'} and all(isinstance(v,str) and v.strip() for v in r['rubric'].values()),'Invalid rubric')
            expected=c['image_alias_map'].get(t['reference_answer'],t['reference_answer']);require(r['normalized_reference']==expected,'Reference normalization changed')
            require(r['normalized_question']==t['question'],'Question rewriting forbidden for this packet')
            approved.append(dict(target_id=tid,episode_alias=ep,query_id=t['query_id'],point=t['point'],subset=status,question=r['normalized_question'],reference_answer=expected,rubric=r['rubric'],rubric_type=r['rubric_type'],related_proxy_ids=r['related_proxy_ids']))
            by[ep][status+'_cells']+=len(arms[ep])
        out.mkdir(parents=True,exist_ok=False)
        cells=[]
        for t in approved:
            ep=t['episode_alias'];tid=t['target_id']
            for arm in arms[ep]:
                aid=arm['arm_id'];cid=f'{aid}_{tid}';b=prefix[ep,aid]+('\n\nEvaluation question: '+t['question']+'\nAnswer:').encode()
                path=f'prompts/{ep}/{cid}.txt';(out/path).parent.mkdir(parents=True,exist_ok=True);(out/path).write_bytes(b)
                cells.append(dict(episode_alias=ep,cell_id=cid,arm_id=aid,target_id=tid,subset=t['subset'],memory_bytes=arm['memory_bytes'],image_hashes=arm['image_hashes'],prompt_path=path,prompt_sha256=sha(b),prompt_bytes=len(b)))
        for h,b in image_bytes.items():
            if any(h in c['image_hashes'] for c in cells): (out/'images').mkdir(exist_ok=True);(out/'images'/f'{h}.jpg').write_bytes(b)
        dump(out/'semantic_audit.json',audit);dump(out/'locked_targets.json',approved);dump(out/'cells.json',cells);dump(out/'allocations.json',arms)
        counts=Counter(r['status'] for r in d['rows']);cc=Counter(c['subset'] for c in cells)
        require(dict(counts)=={'novel':6,'overlap':5,'invalid':1} and dict(cc)=={'novel':94,'overlap':70},'Unexpected review totals')
        summary=dict(protocol=p['protocol'],status='target_rubrics_and_inputs_locked',structural_candidates=12,approved=len(approved),counts=dict(counts),planned_cells=len(cells),cells_by_subset=dict(cc),by_episode=by,novel_episodes=sum(x['novel']>0 for x in by.values()),novel_scenarios=len({x['scenario'] for x in by.values() if x['novel']>0}),novel_image_id_questions=sum(x['point']=='VS' and x['subset']=='novel' for x in approved),model_calls=0,packet_id=PACKET_ID,packet_sha256=PACKET_SHA,decisions_sha256=DECISIONS_SHA,protocol_sha256=PROTOCOL_SHA,decision_lock_sha256=protocol['decision_lock_sha256'],source_archive_sha256=locks['oracle_archive_sha256'],config_hashes=configs,locked_targets_sha256=sha((out/'locked_targets.json').read_bytes()),cells_sha256=sha((out/'cells.json').read_bytes()),scope='Single model-assisted review. Novel means distinct requested proposition, not disjoint evidence; partial/composite overlap excluded from primary. VS tests historical image identity, not proof of visual dependence. No target inference.')
        dump(out/'summary.json',summary)
        dump(out/'manifest.json',{str(f.relative_to(out)):sha(f.read_bytes()) for f in sorted(out.rglob('*')) if f.is_file()})
    return summary

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--packet',type=Path,default=Path('results/memgallery/h7e_target_semantic_audit_v1/target_review_packet.json'))
    ap.add_argument('--protocol',type=Path,default=HERE/'h7e_target_protocol.json')
    ap.add_argument('--prequery-decisions',type=Path,default=HERE/'h7e_prequery_decisions.json')
    ap.add_argument('--decisions',type=Path,default=HERE/'h7e_target_review_decisions.json')
    ap.add_argument('--inventory-summary',type=Path,default=Path('results/memgallery/h7e_target_inventory_v1/summary.json'))
    ap.add_argument('--inventory-candidates',type=Path,default=Path('results/memgallery/h7e_target_inventory_v1/candidates.json'))
    ap.add_argument('--archive',type=Path,default=Path.home()/'Downloads/bamo_h7_final_oracle_audit_v1.zip')
    ap.add_argument('--generation',type=Path,default=Path.home()/'Downloads/bamo_h7_history_probes_v1.zip')
    ap.add_argument('--output',type=Path,default=Path('results/memgallery/h7e_target_inputs_v1'))
    ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    if a.self_test:
        with tempfile.TemporaryDirectory() as tmp:
            x=Path(tmp)/'a';y=Path(tmp)/'b';s=build(a,x);build(a,y)
            require(load(x/'manifest.json')==load(y/'manifest.json'),'Non-reproducible lock')
            print('Self-test passed: actual locked archives and packet; 164 prompt cells, byte-identical rebuild; no inference.');return
    require(not a.output.exists(),'Output already exists; preserve lock')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        dest=Path(tmp)/'lock';s=build(a,dest);dest.rename(a.output)
    print(json.dumps(s,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
