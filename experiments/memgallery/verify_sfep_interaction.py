#!/usr/bin/env python3
"""P003 development-only 2x2 evidence intervention. No benchmark QA or rewards.

The answer model sees only the question, fixed image-position metadata, and the
selected evidence. The separate blinded scoring packet contains the reference.
"""
import argparse
import csv
import json
import random
import tempfile
import time
import urllib.parse
from pathlib import Path

import audit_history_probes as audit
import generate_history_probes_v2 as v2

PROTOCOL = 'bamo-sfep-p003-interaction-v1'
ARMS = {'A00': (False, False), 'A10': (True, False),
        'A01': (False, True), 'A11': (True, True)}
CRITERIA = {
    'visual_specificity': 'Identifies the mountainous landscape and at least one other grounded visual property (clouds, vast scale, or high-altitude plateau); a generic mention of nature alone is insufficient.',
    'text_visual_connection': 'Connects the depicted scenery to the assistant\'s favorable description of the documentary\'s presentation of natural landscapes. A generic statement that Tibet has scenery without this connection is insufficient.'
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha_file(p):
    return v2.sha(p.read_bytes())


def prepare(a):
    eps, hc = v2.load_bundle(a.input)
    cfg = audit.load(a.run/'config.json')
    m = audit.load(a.packet/'manifest.json')
    check(cfg['protocol'] == 'bamo-sfep-development-v3' and cfg['episode_aliases'] == ['ep01'], 'Wrong SFEP pilot')
    check(cfg['input_histories_sha256'] == m['history_sha256'] == hc['histories_sha256'], 'History mismatch')
    check(m['protocol'] == audit.PROTOCOL and m['criteria'] == audit.CRITERIA, 'Wrong audit protocol')
    for fn, k in [('blinded_probes.json','blinded_sha256'),('private_mapping.json','mapping_sha256'),('review.html','html_sha256')]:
        check(sha_file(a.packet/fn) == m[k], 'Packet changed: '+fn)
    check(len(m['sources']) == 1, 'Expected one run')
    for fn,k in [('config.json','config_sha256'),('probes.json','probes_sha256'),('slot_attempts.json','attempts_sha256')]:
        check(sha_file(a.run/fn) == m['sources'][0][k], 'Run changed: '+fn)
    probes = audit.load(a.run/'probes.json')
    rec, mapping = audit.blind(probes)
    check(rec == audit.load(a.packet/'blinded_probes.json') and mapping == audit.load(a.packet/'private_mapping.json'), 'Blinding mismatch')
    pid = audit.sha(audit.canonical(dict(records=rec,mapping=mapping,criteria=audit.CRITERIA,history=m['history_sha256'],sources=m['sources'])))
    check(pid == m['packet_id'], 'Packet ID mismatch')
    # Bind the already completed semantic summary to the original decision file.
    d = audit.load(a.decisions); sc = audit.load(a.review/'config.json')
    check(d['protocol'] == audit.PROTOCOL and d['packet_id'] == sc['packet_id'] == pid and d['completed'] is True, 'Wrong semantic decisions')
    check(sc['decisions_sha256'] == sha_file(a.decisions) and sc['reviewer'] == d['reviewer'], 'Semantic summary provenance mismatch')
    check(len(d['rows']) == len(rec) and {r['review_id'] for r in d['rows']} == {r['review_id'] for r in rec}, 'Decision inventory mismatch')
    passed = [r['review_id'] for r in d['rows'] if set(r['judgments']) == set(audit.CRITERIA) and all(x == 'yes' for x in r['judgments'].values())]
    check(passed == ['P003'], 'Expected P003 as sole semantic pass')
    s = audit.load(a.review/'summary.json')
    check(len(s)==1 and s[0]['passed']==1 and s[0]['requested']==6 and s[0]['passed_dependency_counts']=={'AND':1}, 'Unexpected summary')
    p = next(r for r in rec if r['review_id']=='P003')
    ep = next(e for e in eps if e['episode_alias']==p['episode_alias'])
    units,_ = v2.catalog(ep)
    check(p['dependency']=='AND' and len(p['evidence_groups'])==1 and set(p['evidence_groups'][0])=={'i002','r003:assistant'}, 'Unexpected P003 evidence')
    text = next(e for e in p['evidence'] if e['source_id']=='r003:assistant')
    check(text['unit_id']=='r003:assistant:01' and text['support']==units[text['unit_id']]['support'], 'Text span mismatch')
    check(next(e for e in p['evidence'] if e['source_id']=='i002')['unit_id']=='i002', 'Image evidence mismatch')
    check(ep['images'][1]['image_id']=='i002', 'Historical image position mismatch')
    image = v2.images_for(a.input,ep)[1]  # validates bundle path, byte count and digest
    return p, text['support'], image, cfg, pid, ep['images'][1]['sha256']


def payload(q, text, image, arm, model, context, max_tokens):
    t,v = ARMS[arm]
    prompt = ('Answer the question using the available historical evidence. '
              'Do not invent missing details. If evidence is insufficient, state what is missing. '
              'Give a concise answer.\n\n'
              'Historical image slot 2 (i002): '+('the attached image' if v else '[not retained]')+'\n'
              'Historical assistant text: '+(text if t else '[not retained]')+'\n\nQuestion: '+q)
    message = {'role':'user','content':prompt}
    if v:
        message['images']=[image]
    return {'model':model,'stream':False,'think':False,'messages':[message],
            'options':{'temperature':0,'seed':2026,'num_ctx':context,'num_predict':max_tokens}}


def metrics(r):
    a,b,c,d = (r[k] for k in ARMS)
    return {'memory_sensitivity':d-a,'joint_advantage':d-max(b,c),
            'interaction':d-b-c+a,'text_gain_without_image':b-a,
            'image_gain_without_text':c-a,'text_gain_with_image':d-c,
            'image_gain_with_text':d-b}


def make_scoring_packet(p, answers):
    order=list(ARMS); random.Random(8126).shuffle(order)
    mapping={f'R{i:02d}':k for i,k in enumerate(order,1)}
    public=dict(protocol=PROTOCOL,review_id='P003',question=p['question'],reference_answer=p['reference_answer'],original_scoring_key=p['scoring_key'],rubric=CRITERIA,
                scoring_rule='Each criterion is yes/no/uncertain. Credit paraphrases; do not require exact keywords. Score = (number of yes)/2 only if both judgments are resolved. Judge the answer content, not the inferred evidence condition. Do not penalize a stated limitation unless the requested content is missing.',
                answers=[{'response_id':i,'answer':answers[k]} for i,k in mapping.items()])
    public['packet_id']=audit.sha(audit.canonical(public))
    return public,mapping


def run(a, requester=v2.request):
    p,text,image,cfg,pid,image_sha = prepare(a)
    model=a.model or cfg['model']
    check(model==cfg['model'],'Use the same model as the generator for this diagnostic')
    bodies={k:payload(p['question'],text,image,k,model,a.context,a.max_tokens) for k in ARMS}
    for k,b in bodies.items():
        print(k,'text=',ARMS[k][0],'image=',ARMS[k][1],'prompt_bytes=',len(b['messages'][0]['content'].encode()),flush=True)
    print('Plan: 4 independent answer calls; no judge calls; no benchmark access.',flush=True)
    if a.plan: return
    check(a.output is not None and not a.output.exists(),'Output required and must not exist')
    u=urllib.parse.urlparse(a.url)
    check(u.scheme=='http' and u.hostname in ('localhost','127.0.0.1','::1') and not u.username and not u.password,'Only local HTTP Ollama allowed')
    models=requester(a.url,'/api/tags',timeout=30)['models']
    matches=[m for m in models if model in (m.get('name'),m.get('model'))]
    check(len(matches)==1 and matches[0].get('digest')==cfg['model_digest'],'Installed model digest differs from V3')
    out=a.output; out.mkdir(parents=True); (out/'raw').mkdir(); (out/'prompts').mkdir()
    order=list(ARMS); random.Random(2026).shuffle(order)
    conf=dict(protocol=PROTOCOL,source_packet_id=pid,probe_id='P003',model=model,model_digest=cfg['model_digest'],context=a.context,max_tokens=a.max_tokens,temperature=0,seed=2026,think=False,execution_order=order,image_sha256=image_sha,rubric=CRITERIA,scope='one selected development probe; original image and exact text span; not allocation-level or independent evaluation',script_sha256=sha_file(Path(__file__)))
    v2.dump(out/'config.json',conf)
    answers={}; ledger=[]
    for k in order:
        b=bodies[k]; prompt=b['messages'][0]['content']; (out/'prompts'/f'{k}.txt').write_text(prompt,encoding='utf-8')
        row=dict(arm=k,text_retained=ARMS[k][0],image_retained=ARMS[k][1],prompt_sha256=v2.sha(prompt.encode()),image_sha256=image_sha if ARMS[k][1] else None,status='failed')
        t=time.monotonic()
        try:
            res=requester(a.url,'/api/chat',b,timeout=a.timeout)
            v2.dump(out/'raw'/f'{k}.json',res)
            row.update(prompt_tokens=res.get('prompt_eval_count'),generated_tokens=res.get('eval_count'),done_reason=res.get('done_reason'))
            check(res.get('done') is True and res.get('done_reason')=='stop','Incomplete answer')
            answer=res['message']['content']; check(isinstance(answer,str) and answer.strip(),'Empty answer')
            answers[k]=answer; row['status']='completed'
        except Exception as exc:
            row['error']=str(exc)
        row['seconds']=round(time.monotonic()-t,3); ledger.append(row)
        v2.dump(out/'call_ledger.json',ledger)
        v2.dump(out/'answers_private.json',answers)
        print(k,row['status'],f"seconds={row['seconds']}",row.get('error',''),flush=True)
    check(set(answers)==set(ARMS),'Incomplete experiment; raw results retained. No scores or automatic retries.')
    packet,mapping=make_scoring_packet(p,answers)
    v2.dump(out/'scoring_packet.json',packet); v2.dump(out/'scoring_mapping_private.json',mapping)
    v2.dump(out/'score_decisions_template.json',dict(protocol=PROTOCOL,packet_id=packet['packet_id'],reviewer='',rows=[dict(response_id=i,judgments={k:'' for k in CRITERIA},notes='') for i in mapping]))
    print('Saved:',out,'; upload scoring_packet.json only for blinded content scoring.',flush=True)


def summarize(a):
    root=a.results; p=audit.load(root/'scoring_packet.json'); mapping=audit.load(root/'scoring_mapping_private.json'); answers=audit.load(root/'answers_private.json')
    pid=p.pop('packet_id'); check(pid==audit.sha(audit.canonical(p)),'Scoring packet changed'); p['packet_id']=pid
    check(p['protocol']==PROTOCOL and p['rubric']==CRITERIA and set(mapping.values())==set(ARMS) and len(mapping)==4,'Wrong scoring packet')
    check(p['answers']==[dict(response_id=i,answer=answers[k]) for i,k in mapping.items()],'Answer mapping changed')
    d=audit.load(a.scores); check(d['protocol']==PROTOCOL and d['packet_id']==pid and isinstance(d['reviewer'],str) and d['reviewer'].strip(),'Wrong scoring decisions')
    rows=d['rows']; check(len(rows)==4 and {r['response_id'] for r in rows}==set(mapping),'Wrong scoring inventory')
    result={}; detail=[]
    for r in rows:
        j=r['judgments']; check(set(j)==set(CRITERIA) and set(j.values())<={'yes','no'},'Unresolved or invalid criterion; do not impute a reward')
        check(isinstance(r['notes'],str) and r['notes'].strip(),'Missing scoring explanation')
        k=mapping[r['response_id']]; result[k]=sum(x=='yes' for x in j.values())/2
        detail.append(dict(arm=k,response_id=r['response_id'],**j,reward=result[k],notes=r['notes']))
    check(not a.output.exists(),'Refusing overwrite'); a.output.mkdir(parents=True)
    v2.dump(a.output/'summary.json',dict(protocol=PROTOCOL,packet_id=pid,reviewer=d['reviewer'],rewards=result,**metrics(result),scope='single development probe, descriptive only; rubric differs from benchmark scoring'))
    with (a.output/'scores.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(detail[0])); w.writeheader(); w.writerows(detail)
    print(json.dumps(result,indent=2)); print(json.dumps(metrics(result),indent=2)); print('Saved:',a.output)


def selftest():
    q='How does image 2 relate to the description?'; text='EXACT_EVIDENCE'; image='BASE64_ASSET'
    for k,(t,v) in ARMS.items():
        b=payload(q,text,image,k,'mock',8192,512); m=b['messages'][0]
        assert (text in m['content'])==t and ('images' in m)==v and q in m['content']
        assert ('image 2' in m['content']) and ('reference_answer' not in m['content'])
    assert metrics(dict(A00=0,A10=0,A01=0,A11=1))['interaction']==1
    assert metrics(dict(A00=0,A10=1,A01=1,A11=1))['interaction']==-1
    p=dict(question=q,reference_answer='mock reference',scoring_key=['mock']); ans={k:'Answer '+k for k in ARMS}; packet,mapping=make_scoring_packet(p,ans)
    with tempfile.TemporaryDirectory() as td:
        r=Path(td); v2.dump(r/'scoring_packet.json',packet); v2.dump(r/'scoring_mapping_private.json',mapping); v2.dump(r/'answers_private.json',ans)
        scores=dict(A00=0,A10=0,A01=0,A11=1)
        rows=[dict(response_id=i,judgments={c:'yes' if scores[k] else 'no' for c in CRITERIA},notes='mock test') for i,k in mapping.items()]
        v2.dump(r/'decisions.json',dict(protocol=PROTOCOL,packet_id=packet['packet_id'],reviewer='mock',rows=rows))
        summarize(argparse.Namespace(results=r,scores=r/'decisions.json',output=r/'summary'))
        assert audit.load(r/'summary'/'summary.json')['interaction']==1
    print('Interaction self-tests passed: four payloads, scoring packet, rubric aggregation and interaction arithmetic.')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test',action='store_true'); sub=p.add_subparsers(dest='command')
    r=sub.add_parser('run')
    for f in ('input','run','packet','review','decisions'):
        r.add_argument('--'+f,type=Path,required=True)
    r.add_argument('--output',type=Path); r.add_argument('--model'); r.add_argument('--context',type=int,default=8192); r.add_argument('--max-tokens',type=int,default=512); r.add_argument('--timeout',type=int,default=600); r.add_argument('--url',default='http://127.0.0.1:11434'); r.add_argument('--plan',action='store_true')
    s=sub.add_parser('summarize'); s.add_argument('--results',type=Path,required=True); s.add_argument('--scores',type=Path,required=True); s.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.self_test: selftest()
    elif a.command=='run': run(a)
    elif a.command=='summarize': summarize(a)
    else: p.error('Specify run, summarize, or --self-test')


if __name__=='__main__': main()
