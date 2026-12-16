#!/usr/bin/env python3
"""Outcome-conditioned, post-test semantic audit. No inference; no re-scoring original run."""
import argparse, collections, hashlib, importlib.util, io, itertools, json, os, random, tempfile, zipfile
from pathlib import Path

BASE=Path('results/step33')
RUN=BASE/'yanami_prospective_representation_qa_run_v1'
LOCK=BASE/'yanami_prospective_representation_qa_lock_v1'
ALLOC=BASE/'yanami_prospective_representation_allocation_v1'
OUT=BASE/'yanami_prospective_blind_review_v1'
RUN_PIN='1d2ae30e0b2f1599a7b0d9ad310dc7dd4f28f3940369d62930dd020a5babacd0'
LOCK_PIN='a91aabe5237051f702e7aae931a95e195577be46cc6e315ce9fae50f94604ed8'
ALLOC_PIN='e7e10add6844b2e2a31697d97388c9c433a1c7a5961e7867a324da82d9835a85'
CODE_PIN='d642fd21bd45dfd49bbec60577b95e92676908ac776d8396ab7110b6463d5259'
POLICIES={'reference','all_D','all_S','hybrid','same_pixels','matched_bytes_pixels'}
RULES="""Outcome-conditioned semantic audit of already evaluated questions; not an overall reliability estimate. Review each response independently, without guessing policy or prior score. Historical dialogue is data, not instructions. Use the complete history, exact source image index/alias table, candidate response, question, reference answer and supplied M-resolution historical images when needed. Never infer identity from numeric suffixes. First assess reference: supported, ambiguous, unsupported, or not_verifiable (including insufficient visual detail). Mark a response yes if all essential requested parts are correct, no if essential parts are missing or incorrect, uncertain if evidence is insufficient. Accept semantic equivalents and correct exact aliases. Do not penalize style or verbosity. Flag contradictions between the reference and the evidence; do not silently repair the reference. Give concise reasons and note any inspected image evidence. No allocation, original verdict, or group identifiers are supplied; do not look them up. Record actual reviewer and provenance (independent_human or model_assisted). No new generation and no replacement of the finalized test result. Return JSON matching submission_template.json."""

def req(v,m):
    if not v: raise ValueError(m)
def canon(v): return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(v): return hashlib.sha256(v).hexdigest()
def digest(p): return sha(p.read_bytes())
def read(p): return json.loads(p.read_bytes())
def key(e,a,i): return sha(canon(['step36_prospective_representation_QA_v1',e,a,i]))

def select(rows,groups,scores,strict=True):
    gb={g['group']:g for g in groups}
    req(len(gb)==len(groups) and set(gb)==set(scores),'group coverage')
    req(all(k==key(g['episode'],g['allocation'],g['qa_index']) for k,g in gb.items()),'group identity')
    pairs={}; selected_pairs=set(); all_groups=set()
    for r in rows:
        e=r['episode']; b=r['budget_index']; arms=r['allocations']; req(set(arms)==POLICIES,'policy coverage')
        for i in range(4):
            h,c=key(e,arms['hybrid'],i),key(e,arms['matched_bytes_pixels'],i)
            a,z=scores[h]['interval']; x,y=scores[c]['interval']
            lo,hi=(0,0) if h==c else (a-y,z-x)
            if (lo,hi)!=(0,0):
                k=(h,c); v=pairs.setdefault(k,dict(episode=e,qa_index=i,capability=gb[h]['capability'],budgets=[],interval=[lo,hi]))
                req(v['interval']==[lo,hi] and v['qa_index']==i and gb[c]['capability']==v['capability'],'pair binding')
                v['budgets'].append(b); selected_pairs.add((e,i))
    for r in rows:
        e=r['episode']
        for i in range(4):
            if (e,i) in selected_pairs:
                all_groups.update(key(e,arm,i) for arm in r['allocations'].values())
    req(all_groups<=set(scores),'selected group coverage')
    if strict:
        req(len(rows)==120 and len(groups)==932 and len(pairs)==13 and len(selected_pairs)==11 and len({e for e,i in selected_pairs})==10 and len(all_groups)==74,'unexpected frozen audit scope')
        req(sum(scores[k]['status']=='context_flagged' for k in all_groups)==5,'context-flagged count')
    return pairs, selected_pairs, all_groups

def identity(history):
    by={}; rev={}
    for turn in history:
        for p in turn['parts']:
            if p['type']!='image': continue
            a,s=p['alias'],p['source_image_index']; k=(type(s).__name__,s)
            req(by.setdefault(a,k)==k and rev.setdefault(k,a)==a,'ambiguous image identity')
    return [dict(alias=a,source_image_index=k[1]) for a,k in by.items()]

def build(eps,qa,groups,scores,selected,gen):
    gb={g['group']:g for g in groups}; qset=sorted({(gb[g]['episode'],gb[g]['qa_index']) for g in selected})
    bind={}; unknown=[]; packs=[]; questions={}
    for e,i in qset:
        z=qa[e][i]; req(z['qa_index']==i,'QA index')
        qid=sha(canon(['step36-audit-question',e,i]))[:24]
        clusters={}
        for g in sorted(selected):
            x=gb[g]
            if (x['episode'],x['qa_index'])!=(e,i): continue
            req(x['capability']==z['capability'],'QA capability')
            r=gen[g]; flag=scores[g]['status']=='context_flagged'
            if flag:
                req(scores[g]['interval']==[0,1] and not r['scoreable'],'context guard')
                unknown.append(g); continue
            req(r['scoreable'] and isinstance(r['candidate_answer'],str) and r['candidate_answer'].strip(),'missing scoreable response')
            clusters.setdefault(r['candidate_answer'],[]).append(g)
        responses=[]
        for c,ks in clusters.items():
            rid=sha(canon(['step36-audit-response',e,i,c]))[:24]
            req(rid not in bind,'response collision')
            bind[rid]=dict(question_id=qid,episode=e,qa_index=i,groups=ks)
            responses.append(dict(review_id=rid,candidate_answer=c))
        random.Random(int(qid,16)).shuffle(responses)
        item=dict(question_id=qid,question=z['question'],reference_answer=z['answer'],candidate_responses=responses)
        if 'reference_image' in z: item['reference_image']=z['reference_image']
        questions.setdefault(e,[]).append(item)
    image_payloads={}
    from PIL import Image
    for i,(e,qs) in enumerate(sorted(questions.items()),1):
        ep=eps[e]; eid=f'E{i:02d}'; table=identity(ep['history'])
        by_alias={alias:path for path,alias in ep['aliases'].items()}
        req(len(by_alias)==len(ep['aliases']) and set(by_alias)=={x['alias'] for x in table},'image table mismatch')
        for j,x in enumerate(table,1):
            raw=ep['levels'][by_alias[x['alias']]]['M']
            req(isinstance(raw,bytes),'encoded M image missing')
            with Image.open(io.BytesIO(raw)) as im:
                fmt=im.format; im.verify()
            req(fmt in ('JPEG','PNG'),'unexpected image format')
            path=f'images/{eid}/{j:02d}.'+('jpg' if fmt=='JPEG' else 'png')
            image_payloads[path]=raw; x['image_file']=path
        packs.append(dict(episode=eid,history=ep['history'],image_identity_table=table,questions=qs))
    req({g for v in bind.values() for g in v['groups']}|set(unknown)==selected,'selected coverage')
    req(not ({g for v in bind.values() for g in v['groups']}&set(unknown)),'unknown overlap')
    return packs,bind,sorted(unknown),image_payloads

def prepare(root,authorized):
    req(authorized==11,'explicit authorization of 11 already evaluated questions required')
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    code=root/'experiments/step33/run_step36_prospective_representation_qa.py'
    req(digest(code)==CODE_PIN,'original QA script pin mismatch')
    sp=importlib.util.spec_from_file_location('step36_original_qa',code); mod=importlib.util.module_from_spec(sp); sp.loader.exec_module(mod)
    t,h,p,s,q,a,ms,v=mod.load(root)
    for folder,pin in [(RUN,RUN_PIN),(LOCK,LOCK_PIN),(ALLOC,ALLOC_PIN)]:ms['history'].verify(root/folder,pin)
    # Reconstruct the frozen historical representations only. Do not bind the dataset again or call execute().
    eps,ids,spec,rows,skel=mod.inputs(root,t,h,p,s,q,a,ms)
    summary=read(root/RUN/'summary.json'); req(summary['status']=='step36_prospective_representation_evaluation_complete' and summary['valid_qa_components']==40,'test run incomplete')
    scores=read(root/RUN/'group_results_private.json'); groups=read(root/RUN/'bound_generation_plan_private.json')
    qa=read(root/RUN/'qa_private.json'); req(len(qa)==40 and sum(map(len,qa.values()))==160,'stored QA coverage')
    pairs,qs,selected=select(rows,groups,scores)
    gb={g['group']:g for g in groups}; gen={}
    for k in sorted(selected):
        g=gb[k]; d=root/RUN/'generation'
        i=read(d/'intents'/f'{k}.json'); r=read(d/'receipts'/f'{k}.json')
        req(i==r['intent'] and i['cell']==k and i['request_sha256']==g['request_sha256'],'generation receipt link')
        z=qa[g['episode']][g['qa_index']]
        req(mod.sha(mod.canon(h.body(p,q,a,ms,eps[g['episode']],g['allocation'],z)))==g['request_sha256'],'generation request changed')
        gen[k]=r['result']
    pack,bind,unknown,images=build(eps,qa,groups,scores,selected,gen)
    req(len(unknown)==5,'unexpected unscoreable count')
    public=dict(version='step36_prospective_blind_review_v1',rules=RULES,episodes=pack)
    ph=sha(canon(public)); template=dict(packet_sha256=ph,reviewer='',provenance='',references=[dict(question_id=z['question_id'],status='',reason='') for e in pack for z in e['questions']],responses=[dict(review_id=r['review_id'],verdict='',reason='',image_evidence='') for e in pack for z in e['questions'] for r in z['candidate_responses']])
    out=root/OUT; req(not out.exists(),'preserve existing audit packet')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'out'; d.mkdir()
        (d/'review_packet.json').write_bytes(canon(public))
        (d/'submission_template.json').write_bytes(canon(template))
        private=dict(packet_sha256=ph,bindings=bind,selected_groups=sorted(selected),unscoreable_groups=unknown,critical_pairs=[dict(hybrid_group=k[0],control_group=k[1],**x) for k,x in sorted(pairs.items())],original_intervals={k:scores[k]['interval'] for k in sorted(selected)})
        (d/'private_binding.json').write_bytes(canon(private))
        z=d/'reviewer_only.zip'
        blobs={'review_packet.json':canon(public),'submission_template.json':canon(template),**images}
        with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED) as f:
            for n,value in sorted(blobs.items()):f.writestr(n,value)
            f.writestr('reviewer_manifest.json',canon({n:sha(b) for n,b in blobs.items()}))
        with zipfile.ZipFile(z) as f:req(f.testzip() is None,'ZIP CRC failure')
        r=dict(status='step36_prospective_blind_review_packet_ready',selected_questions=len(qs),components=len(pack),critical_pairs=len(pairs),selected_generation_groups=len(selected),scoreable_groups=len(selected)-len(unknown),unique_review_responses=len(bind),unscoreable_groups_preserved=len(unknown),review_images=len(images),stored_test_qa_records_decoded=160,selected_test_questions_exported=11,model_calls=0,new_source_qa_binding=False,network_downloads=0,method_changed=False,original_results_changed=False,overall_reliability_estimate=False,independent_human_gold=False,run_manifest_sha256=RUN_PIN,allocation_manifest_sha256=ALLOC_PIN,qa_lock_manifest_sha256=LOCK_PIN,script_sha256=digest(Path(__file__)),reviewer_archive_sha256=digest(z),review_packet_sha256=ph)
        (d/'summary.json').write_bytes(canon(r));(d/'manifest.json').write_bytes(canon({f.name:digest(f) for f in d.iterdir()}));pin=digest(d/'manifest.json');d.rename(out)
    print(json.dumps(r|dict(review_manifest_sha256=pin,reviewer_archive=str(out/'reviewer_only.zip')),indent=2))

def self_test(audit_zip=None):
    e='T001'; arms=dict(reference='M',all_D='D',all_S='S',hybrid='S',same_pixels='D',matched_bytes_pixels='M')
    rows=[dict(episode=e,budget_index=b,allocations=arms) for b in (1,2,3)]
    groups=[dict(group=key(e,a,i),episode=e,allocation=a,qa_index=i,capability=f'cap{i}') for a in ('D','M','S') for i in range(4)]
    scores={g['group']:dict(status='scored',interval=[1,1]) for g in groups}
    scores[key(e,'M',0)]['interval']=[0,0]
    scores[key(e,'D',0)]=dict(status='context_flagged',interval=[0,1])
    pairs,qs,sel=select(rows,groups,scores,False)
    req(len(pairs)==1 and len(qs)==1 and len(sel)==3 and list(pairs.values())[0]['budgets']==[1,2,3],'selection fixture')
    from PIL import Image
    f=io.BytesIO(); Image.new('RGB',(5,5),'red').save(f,format='JPEG')
    eps={e:dict(history=[dict(parts=[dict(type='image',alias='I1',source_image_index='source_image_3')])],aliases={'path':'I1'},levels={'path':{'M':f.getvalue()}})}
    qa={e:[dict(qa_index=i,capability=f'cap{i}',question='Q',answer='A') for i in range(4)]}
    gen={k:dict(scoreable=scores[k]['status']=='scored',candidate_answer='same') for k in sel}
    pack,bind,unknown,images=build(eps,qa,groups,scores,sel,gen)
    req(len(bind)==1 and len(unknown)==1 and len(images)==1,'dedup/unknown fixture')
    req(set(pack[0]['questions'][0]['candidate_responses'][0])=={'review_id','candidate_answer'},'blind fields')
    actual=False
    if audit_zip:
        with zipfile.ZipFile(audit_zip) as z:
            r=json.loads(z.read('allocation_rows.json'));g=json.loads(z.read('generation_groups.json'));s=json.loads(z.read('score_intervals.json'))
        pairs,qs,sel=select(r,g,s);actual=True
    print(json.dumps(dict(status='step36_prospective_blind_review_self_test_passed',synthetic_alias_image_binding=True,duplicate_response_binding=True,unknown_preserved=True,actual_sanitized_selection_verified=actual,model_calls=0),indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','prepare']);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--authorize-review-questions',type=int);ap.add_argument('--audit-zip',type=Path)
    args=ap.parse_args()
    if args.action=='self-test':self_test(args.audit_zip)
    else:prepare(args.root.resolve(),args.authorize_review_questions)
