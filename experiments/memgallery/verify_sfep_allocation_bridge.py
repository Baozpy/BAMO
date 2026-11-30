#!/usr/bin/env python3
"""Development-only P003 matched 2x2 block-allocation bridge.

Reuse the original block partition, historical prompt renderer, audited arms,
byte costs and exact L JPEG hash. No benchmark question or score is used in
inference or selection. The audit CSV is consulted for allocation metadata only.
The answer endpoint and rubric are the same as the span-level P003 diagnostic.
"""
import argparse
import base64
import csv
import io
import json
import random
import re
import sys
import tempfile
import time
import urllib.parse
import zipfile
from pathlib import Path

import verify_sfep_interaction as span
import audit_history_probes as audit
import generate_history_probes_v2 as v2

PROTOCOL = 'bamo-sfep-p003-allocation-bridge-v1'
AUDIT_SHA = 'cdef8abd298112fe9be9133cfd17a6a129f3591a9d79cece97840eb700bc3c13'
EPISODE = 'Architecture_Art_Culture_Exhibition_Technology::D8'
ARMS = {'A00': '001:DDDDD', 'A10': '111:DDDDD',
        'A01': '001:DLDDD', 'A11': '111:DLDDD'}
CRITERIA = span.CRITERIA
check = span.check
load = audit.load
dump = v2.dump
sha_file = span.sha_file


def hashes(value):
    # The old CSV may serialize its hash list as JSON or a separated string.
    result = re.findall(r'(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])', value or '')
    if not result:
        check((value or '').strip() in ('', '[]', '()'), 'Unrecognized empty image hash representation')
    return [x.lower() for x in result]


def metadata(path, expected_sha=AUDIT_SHA):
    check(sha_file(path) == expected_sha, 'Unexpected train audit archive SHA-256')
    result = {}
    fields = ('memory_bytes','user_bytes','answer_bytes','image_bytes','retained_rounds','total_rounds')
    with zipfile.ZipFile(path) as z:
        with z.open('results/scored_predictions.csv') as f:
            for r in csv.DictReader(io.TextIOWrapper(f, encoding='utf-8-sig', newline='')):
                if r['episode_id'] != EPISODE or r['allocation'] not in ARMS.values():
                    continue
                # Deliberately do not consume query IDs, answers, scores, or flags.
                m = {k:int(r[k]) for k in fields}
                m['image_hashes'] = hashes(r['image_hashes'])
                a = r['allocation']
                check(a not in result or result[a] == m, 'Allocation metadata differs between old rows: '+a)
                result[a] = m
    check(set(result) == set(ARMS.values()), 'Missing matched allocation arms')
    return {k:result[a] for k,a in ARMS.items()}


def exact_jpeg(path, expected_hash, expected_size):
    # Search only the explicitly supplied development image archive by content.
    # Do not guess filename conventions or recompress an image silently.
    with zipfile.ZipFile(path) as z:
        for entry in z.infolist():
            if entry.is_dir() or entry.file_size != expected_size:
                continue
            blob = z.read(entry)
            if v2.sha(blob) != expected_hash:
                continue
            from PIL import Image
            with Image.open(io.BytesIO(blob)) as im:
                check(im.format == 'JPEG', 'Audited image is not JPEG')
                size = list(im.size)
                im.verify()
            return blob, entry.filename, size
    raise ValueError('Exact audited L JPEG not found in the specified image ZIP; do not use a substitute. Expected '+expected_hash+' ('+str(expected_size)+' bytes)')


def validate_costs(meta, kept, image_hash, image_size):
    for k,(t,v) in span.ARMS.items():
        m = meta[k]
        u = sum(len(r['user'].encode('utf-8')) for r in kept[k])
        a = sum(len(r['assistant'].encode('utf-8')) for r in kept[k])
        check(m['user_bytes']==u and m['answer_bytes']==a and m['retained_rounds']==len(kept[k]), 'Text block/cost mismatch: '+k)
        check(m['image_bytes']==(image_size if v else 0) and m['image_hashes']==([image_hash] if v else []), 'Image cost/hash mismatch: '+k)
        check(m['memory_bytes']==u+a+m['image_bytes'], 'Total cost mismatch: '+k)
    c = {k:m['memory_bytes'] for k,m in meta.items()}
    check(c['A10']-c['A00']==c['A11']-c['A01']>0, 'Text intervention not cost-matched')
    check(c['A01']-c['A00']==c['A11']-c['A10']>0, 'Image intervention not cost-matched')
    return c


def prepare(a):
    p, text, raw_image, cfg, pid, raw_sha = span.prepare(a)
    previous = load(a.span_results/'summary.json')
    check(previous['protocol']==span.PROTOCOL and previous['rewards']=={'A00':0.,'A01':.5,'A10':0.,'A11':1.}, 'Unexpected span result')
    check(previous['packet_id']=='235445dda70228fd938ae5fd7bdd2bfe854d94a1b3164292f3ae5fb700bd7de5', 'Unexpected span scoring packet')
    eps, hc = v2.load_bundle(a.input)
    ep = next(e for e in eps if e['episode_alias']==p['episode_alias'])
    ix = load(a.input/'episode_index.json')
    check(any(x['episode_alias']==p['episode_alias'] and x['episode_id']==EPISODE and x['split']=='train' for x in ix), 'Episode mapping differs')
    check(sha_file(a.observations)==hc['observations_sha256'], 'Prepared observation file changed since export')
    obs = [o for o in load(a.observations) if o['episode_id']==EPISODE]
    check(len(obs)==1, 'Missing or duplicate observation'); o=obs[0]
    check(len(o['history'])==len(ep['rounds'])==14 and len(o['memories'])==len(ep['images'])==5, 'History shape mismatch')
    for i,(r,h) in enumerate(zip(o['history'],ep['rounds']),1):
        check(h['round_id']==f'r{i:03d}' and r['user']==h['user'] and r['assistant']==h['assistant'], 'History mismatch')
        ids=[f'i{j+1:03d}' for j,m in enumerate(o['memories']) if m['image_id'] in r['image_ids']]
        check(set(ids)==set(h['image_ids']), 'Image mapping differs')
    check(text in o['history'][2]['assistant'], 'P003 exact text span missing')
    # Reuse actual repository functions, never call their prepare/run methods.
    sys.path.insert(0,str(a.real_dir.resolve()))
    import build_memgallery_structured_pilot as structure
    import build_memgallery_endpoint_pilot as base
    blocks = structure.blocks(o)
    check(len(blocks)==3 and [r['round'] for b in blocks for r in b]==[r['round'] for r in o['history']], 'Unexpected original block partition')
    target_round = o['history'][2]['round']
    check(target_round not in {r['round'] for r in blocks[2]}, 'P003 target text already present in recent block; planned intervention invalid')
    kept={k:[r for bit,b in zip(arm.split(':')[0],blocks) if bit=='1' for r in b] for k,arm in ARMS.items()}
    meta=metadata(a.train_audit)
    for m in meta.values(): check(m['total_rounds']==len(o['history']), 'Old total-round count differs')
    check(len(meta['A01']['image_hashes'])==1, 'Expected one audited image hash')
    image_hash=meta['A01']['image_hashes'][0]; image_size=meta['A01']['image_bytes']
    costs=validate_costs(meta,kept,image_hash,image_size)
    blob, member, dimensions=exact_jpeg(a.images,image_hash,image_size)
    encoded=base64.b64encode(blob).decode('ascii')
    # Reproduce the known historical rendering path in the original structured pilot.
    old_full=base.history(o,1)
    boundary='Historical conversation:\n'+old_full+'\n\nEvaluation question:'
    bodies={}
    for k,arm in ARMS.items():
        tmask,vmask=arm.split(':')
        prompt=base.make_prompt(o,p['question'],'1:'+vmask)
        check(prompt.count(boundary)==1, 'Original prompt history boundary differs')
        history=structure.make_history(o,kept[k])
        prompt=prompt.replace(boundary,'Historical conversation:\n'+history+'\n\nEvaluation question:',1)
        check(p['question'] in prompt, 'Question missing from original-style prompt')
        check((text in history)==span.ARMS[k][0], 'P003 exact span visibility mismatch')
        message={'role':'user','content':prompt}
        if span.ARMS[k][1]: message['images']=[encoded]
        bodies[k]={'model':cfg['model'],'stream':False,'think':False,'messages':[message],
                   'options':{'temperature':0,'seed':2026,'num_ctx':8192,'num_predict':512}}
    details=dict(protocol=PROTOCOL,episode=EPISODE,review_id='P003',source_semantic_packet=pid,
                 model=cfg['model'],model_digest=cfg['model_digest'],answer_endpoint='/api/chat',context=8192,max_tokens=512,seed=2026,temperature=0,think=False,
                 original_span_summary_sha256=sha_file(a.span_results/'summary.json'),observations_sha256=sha_file(a.observations),train_audit_sha256=AUDIT_SHA,
                 original_image_sha256=raw_sha,low_jpeg_sha256=image_hash,low_jpeg_bytes=image_size,low_jpeg_dimensions=dimensions,image_archive_member=member,
                 block_rounds=[[r['round'] for r in b] for b in blocks],target_round=target_round,
                 allocations=ARMS,metadata=meta,memory_bytes=costs,retained_rounds={k:[r['round'] for r in rr] for k,rr in kept.items()},
                 renderer_sha256={m.__name__:sha_file(Path(m.__file__)) for m in (structure,base)},
                 prompt_sha256={k:v2.sha(b['messages'][0]['content'].encode()) for k,b in bodies.items()},
                 scope='single selected development probe; recent text fixed; additional early and middle text jointly retained; exact audited low JPEG; original-style renderer and same diagnostic chat endpoint; not an independent benchmark evaluation')
    return p,bodies,details


def scoring_packet(p, answers):
    order=list(ARMS); random.Random(76263).shuffle(order)
    mapping={f'R{i:02d}':k for i,k in enumerate(order,1)}
    public=dict(protocol=PROTOCOL,review_id='P003',question=p['question'],reference_answer=p['reference_answer'],original_scoring_key=p['scoring_key'],rubric=CRITERIA,
                scoring_rule='Each criterion is yes/no/uncertain. Credit paraphrases; do not require exact keywords. Score = (number of yes)/2 only if both judgments are resolved. Judge answer content, not inferred condition. Do not penalize stated limitations unless requested content is missing.',
                answers=[{'response_id':i,'answer':answers[k]} for i,k in mapping.items()])
    public['packet_id']=audit.sha(audit.canonical(public))
    return public,mapping


def run(a, requester=v2.request):
    p,bodies,cfg=prepare(a)
    print('Episode:',cfg['episode'],'; target round:',cfg['target_round'],'; blocks:',cfg['block_rounds'])
    print('Audited L JPEG:',cfg['low_jpeg_bytes'],'bytes;',cfg['low_jpeg_dimensions'],'; SHA verified')
    for k,arm in ARMS.items():
        print(k,arm,'memory_bytes=',cfg['memory_bytes'][k],'rounds=',cfg['retained_rounds'][k],'prompt_bytes=',len(bodies[k]['messages'][0]['content'].encode()),flush=True)
    print('Plan: 4 independent allocation-level answer calls; no judge calls; no benchmark reward use.',flush=True)
    if a.plan: return
    check(a.output is not None and not a.output.exists(),'New output directory required')
    u=urllib.parse.urlparse(a.url)
    check(u.scheme=='http' and u.hostname in ('localhost','127.0.0.1','::1') and not u.username and not u.password,'Only local HTTP Ollama allowed')
    matches=[m for m in requester(a.url,'/api/tags',timeout=30)['models'] if cfg['model'] in (m.get('name'),m.get('model'))]
    check(len(matches)==1 and matches[0].get('digest')==cfg['model_digest'],'Installed model digest differs')
    out=a.output; out.mkdir(parents=True); (out/'raw').mkdir(); (out/'prompts').mkdir()
    order=list(ARMS); random.Random(2026).shuffle(order)
    cfg.update(execution_order=order,script_sha256=sha_file(Path(__file__)))
    dump(out/'config.json',cfg)
    for k,b in bodies.items(): (out/'prompts'/f'{k}.txt').write_text(b['messages'][0]['content'],encoding='utf-8')
    answers={}; ledger=[]
    for k in order:
        row=dict(arm=k,allocation=ARMS[k],status='failed',memory_bytes=cfg['memory_bytes'][k],prompt_sha256=cfg['prompt_sha256'][k])
        t=time.monotonic()
        try:
            res=requester(a.url,'/api/chat',bodies[k],timeout=a.timeout)
            dump(out/'raw'/f'{k}.json',res)
            row.update(prompt_tokens=res.get('prompt_eval_count'),generated_tokens=res.get('eval_count'),done_reason=res.get('done_reason'))
            check(res.get('done') is True and res.get('done_reason')=='stop','Incomplete answer')
            answer=res['message']['content']; check(isinstance(answer,str) and answer.strip(),'Empty answer')
            answers[k]=answer; row['status']='completed'
        except Exception as exc: row['error']=str(exc)
        row['seconds']=round(time.monotonic()-t,3); ledger.append(row)
        dump(out/'call_ledger.json',ledger); dump(out/'answers_private.json',answers)
        print(k,row['status'],f"seconds={row['seconds']}",row.get('error',''),flush=True)
    check(set(answers)==set(ARMS),'Incomplete experiment; raw results retained, no automatic retry')
    packet,mapping=scoring_packet(p,answers)
    dump(out/'scoring_packet.json',packet); dump(out/'scoring_mapping_private.json',mapping)
    dump(out/'score_decisions_template.json',dict(protocol=PROTOCOL,packet_id=packet['packet_id'],reviewer='',rows=[dict(response_id=i,judgments={k:'' for k in CRITERIA},notes='') for i in mapping]))
    print('Saved:',out,'; upload scoring_packet.json only.')


def summarize(a):
    root=a.results; cfg=load(root/'config.json'); p=load(root/'scoring_packet.json'); mapping=load(root/'scoring_mapping_private.json'); answers=load(root/'answers_private.json')
    check(cfg['protocol']==PROTOCOL and cfg['allocations']==ARMS,'Wrong configuration')
    pid=p.pop('packet_id'); check(pid==audit.sha(audit.canonical(p)),'Packet changed')
    check(p['protocol']==PROTOCOL and p['rubric']==CRITERIA and len(mapping)==4 and set(mapping.values())==set(ARMS),'Wrong scoring packet')
    check(p['answers']==[dict(response_id=i,answer=answers[k]) for i,k in mapping.items()],'Answer mapping differs')
    d=load(a.scores); check(d['protocol']==PROTOCOL and d['packet_id']==pid and isinstance(d['reviewer'],str) and d['reviewer'].strip(),'Wrong scoring decisions')
    check(len(d['rows'])==4 and {r['response_id'] for r in d['rows']}==set(mapping),'Wrong scoring inventory')
    r={}
    for row in d['rows']:
        j=row['judgments']; check(set(j)==set(CRITERIA) and set(j.values())<={'yes','no'},'Unresolved criterion; no reward imputation')
        check(isinstance(row['notes'],str) and row['notes'].strip(),'Missing score explanation')
        r[mapping[row['response_id']]]=sum(v=='yes' for v in j.values())/2
    # Only a four-arm, single-probe frontier, not the full 20-arm oracle.
    costs=cfg['memory_bytes']; frontier=[]
    for b in sorted(set(costs.values())):
        feasible=[k for k in ARMS if costs[k]<=b]
        opt=max(r[k] for k in feasible)
        frontier.append(dict(budget_bytes=b,best_reward=opt,best_arms=[k for k in feasible if r[k]==opt]))
    summary=dict(protocol=PROTOCOL,packet_id=pid,reviewer=d['reviewer'],rewards=r,**span.metrics(r),memory_bytes=costs,restricted_four_arm_frontier=frontier,scope=cfg['scope'])
    check(not a.output.exists(),'Refusing overwrite'); a.output.mkdir(parents=True)
    dump(a.output/'summary.json',summary); print(json.dumps(summary,indent=2)); print('Saved:',a.output)


def selftest():
    from PIL import Image
    with tempfile.TemporaryDirectory() as td:
        root=Path(td); b=io.BytesIO(); Image.new('RGB',(16,8),'white').save(b,format='JPEG'); img=b.getvalue(); h=v2.sha(img)
        zpath=root/'images.zip'
        with zipfile.ZipFile(zpath,'w') as z: z.writestr('unexpected/name.jpeg',img)
        assert exact_jpeg(zpath,h,len(img))==(img,'unexpected/name.jpeg',[16,8])
        r=[{'user':'abc','assistant':'xy'},{'user':'a','assistant':'b'}]
        kept={'A00':r[1:],'A10':r,'A01':r[1:],'A11':r}
        meta={}
        for k,(t,v) in span.ARMS.items():
            rr=kept[k]; u=sum(len(x['user']) for x in rr); a=sum(len(x['assistant']) for x in rr); ib=len(img) if v else 0
            meta[k]=dict(memory_bytes=u+a+ib,user_bytes=u,answer_bytes=a,image_bytes=ib,retained_rounds=len(rr),total_rounds=2,image_hashes=[h] if v else [])
        costs=validate_costs(meta,kept,h,len(img)); assert costs['A11']==7+len(img)
        f=io.StringIO(); rows=[dict(episode_id=EPISODE,allocation=ARMS[k],**{**m,'image_hashes':json.dumps(m['image_hashes'])},score='DO_NOT_USE') for k,m in meta.items()]; w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows+rows)
        ap=root/'audit.zip'
        with zipfile.ZipFile(ap,'w') as z:z.writestr('results/scored_predictions.csv',f.getvalue())
        assert metadata(ap,sha_file(ap))==meta
        p=dict(question='Q',reference_answer='R',scoring_key=['R']); answers={k:'Answer '+k for k in ARMS}; packet,mapping=scoring_packet(p,answers)
        dump(root/'config.json',dict(protocol=PROTOCOL,allocations=ARMS,memory_bytes=costs,scope='mock'))
        for fn,x in [('scoring_packet.json',packet),('scoring_mapping_private.json',mapping),('answers_private.json',answers)]:dump(root/fn,x)
        target={'A00':0,'A10':0,'A01':.5,'A11':1}
        ds=[]
        for i,k in mapping.items():
            ds.append(dict(response_id=i,judgments={c:('yes' if n<target[k]*2 else 'no') for n,c in enumerate(CRITERIA)},notes='mock'))
        dump(root/'scores.json',dict(protocol=PROTOCOL,packet_id=packet['packet_id'],reviewer='mock',rows=ds))
        summarize(argparse.Namespace(results=root,scores=root/'scores.json',output=root/'summary'))
        assert load(root/'summary'/'summary.json')['interaction']==.5
    print('Allocation bridge self-tests passed: metadata, exact JPEG, cost matching, scoring and restricted frontier.')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test',action='store_true'); sub=p.add_subparsers(dest='command')
    r=sub.add_parser('run')
    for f in ('input','run','packet','review','decisions','span-results','train-audit','images'):
        r.add_argument('--'+f,type=Path,required=True)
    r.add_argument('--observations',type=Path,default=Path('results/memgallery/prepared/train/observations.json'))
    r.add_argument('--real-dir',type=Path,default=Path('experiments/real'))
    r.add_argument('--output',type=Path); r.add_argument('--timeout',type=int,default=600); r.add_argument('--url',default='http://127.0.0.1:11434'); r.add_argument('--plan',action='store_true')
    s=sub.add_parser('summarize')
    for f in ('results','scores','output'): s.add_argument('--'+f,type=Path,required=True)
    a=p.parse_args()
    if a.self_test:selftest()
    elif a.command=='run':run(a)
    elif a.command=='summarize':summarize(a)
    else:p.error('Specify run, summarize or --self-test')

if __name__=='__main__':main()
