#!/usr/bin/env python3
"""P003 development-only image representation ablation. Two new answer calls.
Keep the original allocation bridge prompts and options byte-identical; replace
only the attached JPEG with the original image. Reuse prior D/L observations.
No target QA, no benchmark reward, no judge calls, no automatic retries.
"""
import argparse
import base64
import copy
import io
import json
import random
import tempfile
import time
import urllib.parse
from pathlib import Path
from types import SimpleNamespace

import verify_sfep_allocation_bridge as bridge
import verify_sfep_interaction as span
import audit_history_probes as audit
import generate_history_probes_v2 as v2

PROTOCOL = 'bamo-sfep-p003-image-quality-v1'
PREVIOUS_PACKET = '358e3c55ad85c1b1d983f8ae2cc797d5be29fde3c856b8ecb63f73dd01613dbb'
EXPECTED = {'A00':0.,'A10':0.,'A01':0.,'A11':.5}
ARMS = ('A01','A11')
check, load, dump, sha_file = bridge.check, bridge.load, bridge.dump, bridge.sha_file


def verify_scores(packet, mapping, decisions, protocol, arms):
    p = dict(packet); pid = p.pop('packet_id')
    check(pid == audit.sha(audit.canonical(p)), 'Scoring packet hash mismatch')
    check(p['protocol']==protocol and p['rubric']==span.CRITERIA, 'Wrong packet protocol/rubric')
    ids = {r['response_id'] for r in p['answers']}
    check(len(p['answers'])==len(arms) and set(mapping)==ids and set(mapping.values())==set(arms) and len(mapping)==len(arms), 'Wrong mapping inventory')
    check(decisions['protocol']==protocol and decisions['packet_id']==pid and isinstance(decisions['reviewer'],str) and decisions['reviewer'].strip(), 'Wrong score provenance')
    rows=decisions['rows']; check(len(rows)==len(arms) and {r['response_id'] for r in rows}==ids,'Wrong score inventory')
    scores={}; criteria={}
    for r in rows:
        j=r['judgments']; check(set(j)==set(span.CRITERIA) and set(j.values())<={'yes','no'},'Unresolved criterion; no imputation')
        check(isinstance(r['notes'],str) and r['notes'].strip(),'Missing explanation')
        k=mapping[r['response_id']]; criteria[k]=j; scores[k]=sum(v=='yes' for v in j.values())/2
    return scores,criteria


def replace_image(bodies, image, expected_sha):
    from PIL import Image
    raw=base64.b64decode(image,validate=True)
    check(v2.sha(raw)==expected_sha,'Original image hash mismatch')
    with Image.open(io.BytesIO(raw)) as im:
        dimensions=list(im.size); fmt=im.format; im.verify()
    result={}
    for k in ARMS:
        old=bodies[k]; new=copy.deepcopy(old)
        check(len(old['messages'])==1 and len(old['messages'][0]['images'])==1,'Unexpected old payload')
        new['messages'][0]['images']=[image]
        stripped=copy.deepcopy(new); stripped['messages'][0]['images']=old['messages'][0]['images']
        check(stripped==old,'Non-image payload changed')
        result[k]=new
    return result,dict(sha256=expected_sha,bytes=len(raw),dimensions=dimensions,format=fmt)


def prepare(a):
    p,bodies,cfg=bridge.prepare(a)
    old=load(a.bridge_run/'config.json')
    for k,v in cfg.items(): check(old.get(k)==v,'Bridge configuration mismatch: '+k)
    check(old.get('script_sha256')==sha_file(Path(bridge.__file__)),'Bridge script changed')
    old_packet=load(a.bridge_run/'scoring_packet.json'); mapping=load(a.bridge_run/'scoring_mapping_private.json')
    check(old_packet['packet_id']==PREVIOUS_PACKET,'Unexpected bridge packet')
    previous=load(a.bridge_results/'summary.json')
    check(previous['protocol']==bridge.PROTOCOL and previous['packet_id']==PREVIOUS_PACKET and previous['memory_bytes']==cfg['memory_bytes'],'Bridge summary mismatch')
    check(old_packet['question']==p['question'] and old_packet['reference_answer']==p['reference_answer'] and old_packet['original_scoring_key']==p['scoring_key'],'Question or rubric changed')
    scores,criteria=verify_scores(old_packet,mapping,load(a.bridge_scores),bridge.PROTOCOL,tuple(bridge.ARMS))
    check(scores==previous['rewards']==EXPECTED,'Unexpected bridge rewards')
    check(previous['reviewer']==load(a.bridge_scores)['reviewer'],'Bridge reviewer mismatch')
    answers=load(a.bridge_run/'answers_private.json')
    check(old_packet['answers']==[dict(response_id=i,answer=answers[k]) for i,k in mapping.items()],'Bridge answer mapping changed')
    for k,b in bodies.items():
        check((a.bridge_run/'prompts'/f'{k}.txt').read_bytes()==b['messages'][0]['content'].encode(),'Historical prompt mismatch: '+k)
        response=load(a.bridge_run/'raw'/f'{k}.json')
        check(response.get('done') is True and response.get('done_reason')=='stop' and response['message']['content']==answers[k],'Bridge raw response mismatch')
    _,_,image,_,_,raw_sha=span.prepare(a)
    check(raw_sha==cfg['original_image_sha256'],'Original image provenance mismatch')
    new,info=replace_image(bodies,image,raw_sha)
    check(info['sha256']!=cfg['low_jpeg_sha256'],'Image representations identical')
    costs={k:cfg['memory_bytes'][k]-cfg['low_jpeg_bytes']+info['bytes'] for k in ARMS}
    conf=dict(protocol=PROTOCOL,review_id='P003',model=cfg['model'],model_digest=cfg['model_digest'],prompt_sha256={k:cfg['prompt_sha256'][k] for k in ARMS},options=new['A01']['options'],low_image=dict(bytes=cfg['low_jpeg_bytes'],dimensions=cfg['low_jpeg_dimensions'],sha256=cfg['low_jpeg_sha256']),original_image=info,prior_rewards=scores,prior_criteria=criteria,prior_costs=cfg['memory_bytes'],original_costs=costs,prior_packet_id=PREVIOUS_PACKET,prior_summary_sha256=sha_file(a.bridge_results/'summary.json'),prior_scores_sha256=sha_file(a.bridge_scores),prior_config_sha256=sha_file(a.bridge_run/'config.json'),script_sha256=sha_file(Path(__file__)),scope='single selected development probe; only attached image representation changed versus prior L conditions; historical controls reused, not contemporaneous; original bytes charged; not independent benchmark')
    return p,new,conf


def packet(p,answers):
    order=list(ARMS); random.Random(32921).shuffle(order)
    mapping={f'R{i:02d}':k for i,k in enumerate(order,1)}
    public=dict(protocol=PROTOCOL,review_id='P003',question=p['question'],reference_answer=p['reference_answer'],original_scoring_key=p['scoring_key'],rubric=span.CRITERIA,scoring_rule='Each criterion is yes/no/uncertain. Credit paraphrases; do not require exact keywords. Score = (number of yes)/2 only if both judgments are resolved. Judge answer content, not inferred condition. Do not penalize stated limitations unless requested content is missing.',answers=[dict(response_id=i,answer=answers[k]) for i,k in mapping.items()])
    public['packet_id']=audit.sha(audit.canonical(public)); return public,mapping


def run(a, requester=v2.request):
    p,bodies,cfg=prepare(a)
    print('Low JPEG:',cfg['low_image']); print('Original:',cfg['original_image'])
    for k in ARMS: print(k,'same prompt/options; original memory bytes=',cfg['original_costs'][k], 'old=',cfg['prior_costs'][k])
    print('Plan: 2 new independent answer calls; 4 historical D/L controls reused; no judge calls.')
    if a.plan:return
    check(a.output is not None and not a.output.exists(),'New output directory required')
    u=urllib.parse.urlparse(a.url); check(u.scheme=='http' and u.hostname in ('localhost','127.0.0.1','::1') and not u.username and not u.password,'Only local HTTP Ollama allowed')
    matches=[m for m in requester(a.url,'/api/tags',timeout=30)['models'] if cfg['model'] in (m.get('name'),m.get('model'))]
    check(len(matches)==1 and matches[0].get('digest')==cfg['model_digest'],'Model digest mismatch')
    out=a.output; out.mkdir(parents=True); (out/'raw').mkdir(); (out/'prompts').mkdir()
    order=list(ARMS); random.Random(2026).shuffle(order); cfg['execution_order']=order
    dump(out/'config.json',cfg); answers={}; ledger=[]
    for k in order:
        b=bodies[k]; prompt=b['messages'][0]['content']; (out/'prompts'/f'{k}.txt').write_text(prompt,encoding='utf-8')
        row=dict(arm=k,status='failed',memory_bytes=cfg['original_costs'][k],prompt_sha256=cfg['prompt_sha256'][k],image_sha256=cfg['original_image']['sha256']); start=time.monotonic()
        try:
            res=requester(a.url,'/api/chat',b,timeout=a.timeout); dump(out/'raw'/f'{k}.json',res)
            row.update(prompt_tokens=res.get('prompt_eval_count'),generated_tokens=res.get('eval_count'),done_reason=res.get('done_reason'))
            check(res.get('done') is True and res.get('done_reason')=='stop','Incomplete response')
            answer=res['message']['content']; check(isinstance(answer,str) and answer.strip(),'Empty answer')
            answers[k]=answer; row['status']='completed'
        except Exception as exc: row['error']=str(exc)
        row['seconds']=round(time.monotonic()-start,3); ledger.append(row); dump(out/'call_ledger.json',ledger); dump(out/'answers_private.json',answers)
        print(k,row['status'],'seconds=',row['seconds'],row.get('error',''),flush=True)
    check(set(answers)==set(ARMS),'Incomplete run; preserved raw outputs; no automatic retry')
    public,mapping=packet(p,answers); dump(out/'scoring_packet.json',public); dump(out/'scoring_mapping_private.json',mapping)
    dump(out/'score_decisions_template.json',dict(protocol=PROTOCOL,packet_id=public['packet_id'],reviewer='',rows=[dict(response_id=i,judgments={k:'' for k in span.CRITERIA},notes='') for i in mapping]))
    print('Saved:',out,'; upload scoring_packet.json only.')


def compare(cfg,new,new_criteria):
    old=cfg['prior_rewards']; orig={**old,**new}
    delta={k:new[k]-old[k] for k in ARMS}
    cells=[]
    for t in (0,1):
        no=f'A{t}0'; yes=f'A{t}1'
        for quality,r,c,j in [('D',old[no],cfg['prior_costs'][no],cfg['prior_criteria'][no]),('L',old[yes],cfg['prior_costs'][yes],cfg['prior_criteria'][yes]),('Original',new[yes],cfg['original_costs'][yes],new_criteria[yes])]:
            cells.append(dict(extra_text=t,quality=quality,reward=r,memory_bytes=c,criteria=j))
    return dict(cells=cells,low_metrics=span.metrics(old),original_metrics=span.metrics(orig),original_minus_low=delta,interaction_change=delta['A11']-delta['A01'],visual_specificity_change={k:int(new_criteria[k]['visual_specificity']=='yes')-int(cfg['prior_criteria'][k]['visual_specificity']=='yes') for k in ARMS})


def summarize(a):
    root=a.results; cfg=load(root/'config.json'); public=load(root/'scoring_packet.json'); mapping=load(root/'scoring_mapping_private.json'); answers=load(root/'answers_private.json')
    check(cfg['protocol']==PROTOCOL and cfg['prior_rewards']==EXPECTED,'Wrong run config')
    check(public['answers']==[dict(response_id=i,answer=answers[k]) for i,k in mapping.items()],'Answer mapping mismatch')
    for k in ARMS:
        check(sha_file(root/'prompts'/f'{k}.txt')==cfg['prompt_sha256'][k],'Prompt changed')
        raw=load(root/'raw'/f'{k}.json'); check(raw.get('done') is True and raw.get('done_reason')=='stop' and raw['message']['content']==answers[k],'Raw response mismatch')
    ds=load(a.scores); new,crit=verify_scores(public,mapping,ds,PROTOCOL,ARMS)
    summary=dict(protocol=PROTOCOL,packet_id=public['packet_id'],reviewer=ds['reviewer'],**compare(cfg,new,crit),scope=cfg['scope'])
    check(not a.output.exists(),'Refusing overwrite'); a.output.mkdir(parents=True); dump(a.output/'summary.json',summary); print(json.dumps(summary,indent=2)); print('Saved:',a.output)


def selftest():
    from PIL import Image
    b=io.BytesIO(); Image.new('RGB',(20,10),'blue').save(b,format='PNG'); raw=b.getvalue()
    image=base64.b64encode(raw).decode(); bodies={k:dict(model='mock',messages=[dict(role='user',content='same '+k,images=['old'])],options={'seed':2026}) for k in ARMS}
    new,info=replace_image(bodies,image,v2.sha(raw)); assert info['dimensions']==[20,10] and bodies['A01']['messages'][0]['images']==['old']
    p=dict(question='Q',reference_answer='R',scoring_key=['R']); answers={k:'Answer '+k for k in ARMS}; public,mapping=packet(p,answers)
    ds=dict(protocol=PROTOCOL,packet_id=public['packet_id'],reviewer='mock',rows=[dict(response_id=i,judgments=dict(visual_specificity='yes',text_visual_connection='yes' if k=='A11' else 'no'),notes='mock') for i,k in mapping.items()])
    r,j=verify_scores(public,mapping,ds,PROTOCOL,ARMS)
    prior={k:dict(visual_specificity='no',text_visual_connection='yes' if k=='A11' else 'no') for k in bridge.ARMS}
    cfg=dict(prior_rewards=EXPECTED,prior_criteria=prior,prior_costs=dict(A00=3327,A10=5982,A01=6770,A11=9425),original_costs=dict(A01=10000,A11=12655))
    s=compare(cfg,r,j); assert len(s['cells'])==6 and s['original_metrics']['interaction']==.5 and s['interaction_change']==0 and s['original_minus_low']=={'A01':.5,'A11':.5}
    print('Image-quality self-tests passed: exact non-image payload, packet scoring, D/L/original comparison.')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test',action='store_true'); sub=p.add_subparsers(dest='command'); r=sub.add_parser('run')
    for f in ('input','run','packet','review','decisions','span-results','train-audit','images','bridge-run','bridge-results','bridge-scores'):r.add_argument('--'+f,type=Path,required=True)
    r.add_argument('--observations',type=Path,default=Path('results/memgallery/prepared/train/observations.json')); r.add_argument('--real-dir',type=Path,default=Path('experiments/real')); r.add_argument('--output',type=Path); r.add_argument('--timeout',type=int,default=600); r.add_argument('--url',default='http://127.0.0.1:11434'); r.add_argument('--plan',action='store_true')
    s=sub.add_parser('summarize')
    for f in ('results','scores','output'):s.add_argument('--'+f,type=Path,required=True)
    a=p.parse_args()
    if a.self_test:selftest()
    elif a.command=='run':run(a)
    elif a.command=='summarize':summarize(a)
    else:p.error('Specify run, summarize or --self-test')

if __name__=='__main__':main()
