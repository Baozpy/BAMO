#!/usr/bin/env python3
"""H5a: freeze a five-probe development pool and verify all 20 audited arms.
Only history, semantic review, allocation metadata and image bytes are used.
No benchmark QA or rewards consumed. No test access or model calls.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path
import audit_history_probes as audit
import generate_history_probes_v2 as gen
import verify_sfep_allocation_bridge as bridge

PROTOCOL = 'bamo-history-probe-pool-dev-v1'
EPISODE = bridge.EPISODE
# Fixed, post-audit development selection. Do not compare generator methods on this pool.
KEEP = {'v2': ['P004','P006','P010','P015'], 'v3': ['P003']}
DUPLICATES = {'P008':'P004','P016':'P006'}
RUBRICS = {
 'v2:P004': {'theme':'States harmonious coexistence or harmony between humans and nature as the documentary theme.', 'setting':'Identifies the Tibetan Plateau as the setting of that theme.'},
 'v2:P006': {'subject':'Identifies the girls on the poster as the relevant visual element.', 'detail':'Specifies that there are two girls and that they are running.'},
 'v2:P010': {'faith':'Identifies both purity and steadfastness (or equivalent qualities) of the pilgrims\' faith.', 'conduct':'Identifies both inner peace and perseverance as highlighted qualities.'},
 'v2:P015': {'harmony':'States harmonious coexistence between humans and nature.', 'dependence':'States mutual dependence or interdependence between humans and nature.'},
 'v3:P003': bridge.CRITERIA,
}
check = audit.require
load = audit.load
dump = gen.dump
sha = gen.sha


def reviewed(packet, decisions, summary_dir, hc):
    m=load(packet/'manifest.json'); r=load(packet/'blinded_probes.json'); mp=load(packet/'private_mapping.json')
    check(m['protocol']==audit.PROTOCOL and m['criteria']==audit.CRITERIA and m['history_sha256']==hc['histories_sha256'],'Audit contract mismatch')
    for fn,k in [('blinded_probes.json','blinded_sha256'),('private_mapping.json','mapping_sha256'),('review.html','html_sha256')]:
        check(sha((packet/fn).read_bytes())==m[k], 'Changed audit file: '+fn)
    pid=sha(audit.canonical(dict(records=r,mapping=mp,criteria=audit.CRITERIA,history=m['history_sha256'],sources=m['sources'])))
    d=load(decisions); s=load(summary_dir/'config.json')
    check(pid==m['packet_id']==d['packet_id']==s['packet_id'] and d['protocol']==audit.PROTOCOL and d['completed'] is True,'Wrong review packet')
    check(s['decisions_sha256']==sha(decisions.read_bytes()) and s['reviewer']==d['reviewer'],'Review decisions not bound to completed summary')
    byid={x['review_id']:x for x in d['rows']}; record={x['review_id']:x for x in r}; mapping={x['review_id']:x for x in mp}
    check(len(byid)==len(record)==len(mapping)==len(d['rows'])==len(r)==len(mp) and set(byid)==set(record)==set(mapping),'Bad review inventory')
    for x in byid.values(): check(set(x['judgments'])==set(audit.CRITERIA) and all(j in audit.CHOICES for j in x['judgments'].values()),'Invalid judgment')
    passed={k for k,v in byid.items() if all(j=='yes' for j in v['judgments'].values())}
    return record,mapping,passed,dict(packet_id=pid,reviewer=d['reviewer'],decisions_sha256=sha(decisions.read_bytes()))


def pool(a,hc):
    p=[]; provenance={}
    for version in ('v2','v3'):
        records,mapping,passed,prov=reviewed(getattr(a,version+'_packet'),getattr(a,version+'_decisions'),getattr(a,version+'_review'),hc)
        expected=set(KEEP[version]) | (set(DUPLICATES) if version=='v2' else set())
        check(passed==expected,'Reviewed pass set differs: '+version)
        check(len(records)==(18 if version=='v2' else 6),'Unexpected pilot inventory')
        for k in KEEP[version]:
            r=records[k]; m=mapping[k]
            check(r['episode_alias']==m['episode_alias']=='ep01' and r['dependency']==m['dependency'],'Wrong episode/dependency')
            p.append(dict(probe_id=f'Q{len(p)+1:02d}',source_version=version,source_review_id=k,source_probe_id=m['probe_id'],method=m['method'],**{x:r[x] for x in ('question','reference_answer','scoring_key','evidence','evidence_groups','dependency')},rubric=RUBRICS[version+':'+k]))
        provenance[version]=dict(**prov,passed=sorted(passed),requested=len(records))
    return p,provenance


def read_metadata(path, expected_sha=bridge.AUDIT_SHA):
    check(sha(path.read_bytes())==expected_sha,'Wrong development train archive SHA')
    fields=('memory_bytes','user_bytes','answer_bytes','image_bytes','retained_rounds','total_rounds')
    meta={}
    with zipfile.ZipFile(path) as z:
        with z.open('results/scored_predictions.csv') as f:
            for r in csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig',newline='')):
                if r['episode_id']!=EPISODE: continue
                arm=r['allocation']; row={k:int(r[k]) for k in fields}; row['image_hashes']=bridge.hashes(r['image_hashes'])
                check(arm not in meta or meta[arm]==row,'Inconsistent arm metadata: '+arm)
                meta[arm]=row
    check(len(meta)==20 and '000:DDDDD' in meta and '111:LLLLL' in meta,'Unexpected original arm inventory')
    return meta


def find_images(path,meta):
    # Full image hashes in original attachment order. Singleton rows independently confirm the mapping.
    full=meta['111:LLLLL']['image_hashes']; check(len(full)==5,'Expected five full image hashes')
    sizes={}
    for i,h in enumerate(full):
        arm='111:'+'D'*i+'L'+'D'*(4-i); row=meta[arm]
        check(row['image_hashes']==[h],'Singleton image order mismatch: '+arm)
        check(h not in sizes or sizes[h]==row['image_bytes'],'Inconsistent JPEG bytes')
        sizes[h]=row['image_bytes']
    blobs={}; descriptions={}
    for h,n in sizes.items():
        blob,member,dim=bridge.exact_jpeg(path,h,n)
        blobs[h]=blob; descriptions[h]=dict(bytes=n,dimensions=dim,member=member)
    return full,blobs,descriptions


def render(o,blocks,meta,full,blobs,probes,structure,base):
    check(len(blocks)==3 and [r['round'] for b in blocks for r in b]==[r['round'] for r in o['history']],'Original block partition differs')
    original=base.history(o,1)
    boundary='Historical conversation:\n'+original+'\n\nEvaluation question:'
    arms=[]; cells=[]; prompts={}
    for i,(arm,m) in enumerate(sorted(meta.items(),key=lambda kv:(kv[1]['memory_bytes'],kv[0]))):
        check(re.fullmatch('[01]{3}:[DL]{5}',arm) is not None,'Bad allocation ID')
        t,v=arm.split(':'); kept=[r for bit,b in zip(t,blocks) if bit=='1' for r in b]
        hashes=[h for bit,h in zip(v,full) if bit=='L']; u=sum(len(r['user'].encode()) for r in kept); ans=sum(len(r['assistant'].encode()) for r in kept); ib=sum(len(blobs[h]) for h in hashes)
        check(m['user_bytes']==u and m['answer_bytes']==ans and m['image_bytes']==ib and m['memory_bytes']==u+ans+ib and m['image_hashes']==hashes and m['retained_rounds']==len(kept) and m['total_rounds']==len(o['history']),'Exact cost/hash mismatch: '+arm)
        aid=f'A{i:02d}'; arms.append(dict(arm_id=aid,allocation=arm,**m,kept_rounds=[r['round'] for r in kept]))
        history=structure.make_history(o,kept)
        for q in probes:
            prompt=base.make_prompt(o,q['question'],'1:'+v)
            check(prompt.count(boundary)==1,'Old prompt boundary mismatch')
            prompt=prompt.replace(boundary,'Historical conversation:\n'+history+'\n\nEvaluation question:',1)
            check(q['question'] in prompt,'Question missing')
            cid=aid+'_'+q['probe_id']; prompts[cid]=prompt
            cells.append(dict(cell_id=cid,arm_id=aid,probe_id=q['probe_id'],allocation=arm,memory_bytes=m['memory_bytes'],prompt_sha256=sha(prompt.encode()),image_hashes=hashes))
    check(len(cells)==len(arms)*len(probes) and len(prompts)==len(cells),'Cell inventory mismatch')
    return arms,cells,prompts


def prepare(a):
    eps,hc=gen.load_bundle(a.input); ep=next(x for x in eps if x['episode_alias']=='ep01')
    ix=load(a.input/'episode_index.json'); check(any(x['episode_alias']=='ep01' and x['episode_id']==EPISODE and x['split']=='train' for x in ix),'Wrong episode mapping')
    check(sha(a.observations.read_bytes())==hc['observations_sha256'],'Observations changed since export')
    obs=[o for o in load(a.observations) if o['episode_id']==EPISODE]; check(len(obs)==1,'Missing episode'); o=obs[0]
    check(len(o['history'])==len(ep['rounds'])==14 and len(o['memories'])==len(ep['images'])==5,'History shape mismatch')
    gen.images_for(a.input,ep)
    for i,(r,h) in enumerate(zip(o['history'],ep['rounds']),1):
        check(h['round_id']==f'r{i:03d}' and r['user']==h['user'] and r['assistant']==h['assistant'],'History mismatch')
        ids=[f'i{j+1:03d}' for j,m in enumerate(o['memories']) if m['image_id'] in r['image_ids']]
        check(set(ids)==set(h['image_ids']),'Image identity mismatch')
    probes,provenance=pool(a,hc)
    units,_=gen.catalog(ep)
    for q in probes:
        for e in q['evidence']:
            u=units[e['unit_id']]; check(e['source_id']==u['source_id'],'Evidence source mismatch')
            if u['kind']=='text': check(e['support']==u['support'],'Evidence text changed')
    meta=read_metadata(a.train_audit); full,blobs,images=find_images(a.images,meta)
    sys.path.insert(0,str(a.real_dir.resolve()))
    import build_memgallery_structured_pilot as structure
    import build_memgallery_endpoint_pilot as base
    blocks=structure.blocks(o); arms,cells,prompts=render(o,blocks,meta,full,blobs,probes,structure,base)
    # Same answer model as completed bridge, without using its observed rewards.
    bc=load(a.bridge_run/'config.json'); check(bc['protocol']==bridge.PROTOCOL and bc['episode']==EPISODE,'Wrong bridge configuration')
    check(bc['train_audit_sha256']==bridge.AUDIT_SHA and bc['observations_sha256']==hc['observations_sha256'],'Bridge provenance differs')
    renderer={m.__name__:sha(Path(m.__file__).read_bytes()) for m in (structure,base)}
    check(renderer==bc['renderer_sha256'],'Renderer changed since bridge')
    # Verify old P003 prompt parity on the four previously exercised arms, but do not import their rewards.
    byalloc={x['allocation']:x for x in cells if x['probe_id']=='Q05'}
    for k,arm in bridge.ARMS.items(): check(byalloc[arm]['prompt_sha256']==bc['prompt_sha256'][k],'P003 bridge prompt mismatch: '+k)
    cfg=dict(protocol=PROTOCOL,episode=EPISODE,history_sha256=hc['histories_sha256'],observations_sha256=hc['observations_sha256'],train_audit_sha256=bridge.AUDIT_SHA,renderer_sha256=renderer,script_sha256=sha(Path(__file__).read_bytes()),semantic_review=provenance,deduplicated_v2=DUPLICATES,requested_generation_slots=24,semantic_passes=7,unique_selected=5,arm_count=len(arms),cell_count=len(cells),model=bc['model'],model_digest=bc['model_digest'],options=dict(temperature=0,seed=2026,num_ctx=8192,num_predict=512),answer_endpoint='/api/chat',think=False,block_rounds=[[r['round'] for r in b] for b in blocks],images=images,scope='post-audit single development episode; fixed mixed-method pool; no generator comparison, no benchmark rewards or QA used, no independent evaluation')
    print('Episode:',EPISODE)
    for q in probes: print(q['probe_id'],q['source_version']+':'+q['source_review_id'],q['dependency'],q['question'])
    print('Audited arms:',len(arms),'JPEG assets:',len(blobs),'Prospective reward cells:',len(cells))
    print('P003 bridge prompt parity: PASS; no old rewards imported.')
    if a.plan: return
    check(a.output is not None and not a.output.exists(),'New output required')
    out=a.output; out.mkdir(parents=True); (out/'prompts').mkdir(); (out/'images').mkdir()
    for h,blob in blobs.items(): (out/'images'/f'{h}.jpg').write_bytes(blob)
    for cid,p in prompts.items(): (out/'prompts'/f'{cid}.txt').write_bytes(p.encode())
    for fn,obj in [('probes.json',probes),('allocations.json',arms),('cells.json',cells)]: dump(out/fn,obj)
    cfg['manifest_hashes']={fn:sha((out/fn).read_bytes()) for fn in ('probes.json','allocations.json','cells.json')}; dump(out/'config.json',cfg)
    print('Saved:',out,'; no answer or judge calls.')


def selftest():
    from types import SimpleNamespace
    hist=[dict(round=f'r{i}',user='x',assistant='yy',image_ids=[]) for i in range(3)]
    o={'history':hist}; blocks=[[r] for r in hist]; full=[str(i) for i in range(5)]; blobs={h:b'x' for h in full}
    base=SimpleNamespace(history=lambda o,x:'all',make_prompt=lambda o,q,v:'Historical conversation:\nall\n\nEvaluation question:'+q+' '+v)
    structure=SimpleNamespace(make_history=lambda o,k:'|'.join(r['round'] for r in k))
    meta={'000:DDDDD':dict(memory_bytes=0,user_bytes=0,answer_bytes=0,image_bytes=0,retained_rounds=0,total_rounds=3,image_hashes=[]),'101:LDLDD':dict(memory_bytes=8,user_bytes=2,answer_bytes=4,image_bytes=2,retained_rounds=2,total_rounds=3,image_hashes=['0','2'])}
    arms,cells,prompts=render(o,blocks,meta,full,blobs,[dict(probe_id='Q01',question='q?')],structure,base)
    check(len(cells)==2 and cells[1]['image_hashes']==['0','2'] and 'r0|r2' in prompts['A01_Q01'],'Render test')
    meta['101:LDLDD']['memory_bytes']=9
    try: render(o,blocks,meta,full,blobs,[dict(probe_id='Q01',question='q?')],structure,base)
    except ValueError: pass
    else: raise AssertionError('Wrong cost accepted')
    check(len(RUBRICS)==5 and all(len(r)==2 for r in RUBRICS.values()),'Rubric inventory')
    print('History pool self-tests passed: exact arm costs, attachment order, renderer, rubric inventory.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('input','v2-packet','v2-decisions','v2-review','v3-packet','v3-decisions','v3-review','train-audit','images','bridge-run','output'): p.add_argument('--'+k,type=Path)
    p.add_argument('--observations',type=Path,default=Path('results/memgallery/prepared/train/observations.json')); p.add_argument('--real-dir',type=Path,default=Path('experiments/real')); p.add_argument('--plan',action='store_true'); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: selftest(); return
    for k in ('input','v2_packet','v2_decisions','v2_review','v3_packet','v3_decisions','v3_review','train_audit','images','bridge_run'): check(getattr(a,k) is not None,'Missing --'+k.replace('_','-'))
    prepare(a)

if __name__=='__main__': main()
