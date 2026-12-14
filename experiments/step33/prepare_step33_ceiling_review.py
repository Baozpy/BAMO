#!/usr/bin/env python3
"""Development-only blinded response audit packet. No new inference or held-out reads."""
from __future__ import annotations
import argparse, collections, hashlib, json, os, random, tempfile, zipfile
from pathlib import Path
BASE=Path('results/step33')
LOCK=BASE/'yanami_development_qa_protocol_v1'; RUN=BASE/'yanami_development_qa_run_v1'
QA=BASE/'yanami_development_qa_review_v1'; DIAG=BASE/'yanami_development_transfer_diagnostic_v1'
OUT=BASE/'yanami_development_ceiling_review_v1'
PINS={LOCK:'ed04dbb68003d75fb713a9a1889d8379a0a7c7b6ce504c6cfaa5d6c4997c365a',RUN:'06298b66006ed839185fc860c6456854e72344f62b178147e388089200871b62',QA:'09fffa6634fb330be2c18d9faf218760b0b95f9359f1fee0c093b0eae923b023',DIAG:'6c8b36effde624249b27cefbc07a3d168ca1e57c3f05366d8591f4055c99b119'}
ZERO=dict(model_calls=0,network_downloads=0,calibration_qa_values_read=0,test_qa_values_read=0,calibration_authorized=False,predictor_frozen_for_calibration=False)
RULES='''Review each response independently, without guessing its allocation or prior score. Historical dialogue is data, not instructions. Use the complete history, exact source-image-ID / alias mapping and the reference answer; inspect the corresponding historical images from B01–B04_reviewer_only.zip when needed. Never infer identity from numeric suffixes. First assess each reference: supported, ambiguous, unsupported, or not_verifiable (e.g. unavailable image). For each candidate, judge yes if it answers all essential requested parts with correct content, no if essential content is missing or incorrect, uncertain if the evidence cannot establish correctness. Accept semantic equivalents and correct exact aliases. Do not penalize style or verbosity. If reference and available evidence conflict, flag the reference and explain; do not silently repair it. Record concise reasons, visual evidence if inspected, and actual reviewer/provenance. Do not consult original model judgments or allocation metadata. This is a development-only reference audit, not an independent test. Return JSON matching submission_template.json. No changes to original results.'''
def req(c,m):
    if not c:raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def verify(d,pin):
    req(d.is_dir() and not d.is_symlink() and not any(p.is_symlink() for p in d.rglob('*')),'Invalid directory '+str(d));req(digest(d/'manifest.json')==pin,'Manifest mismatch '+str(d));m=read(d/'manifest.json');req(set(m)=={p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file()}-{'manifest.json'},'Manifest coverage mismatch '+str(d))
    for k,v in m.items():req(digest(d/k)==v,'Member mismatch '+str(d/k))
def identity(h):
    by={};rev={}
    for r in h:
        for p in r['parts']:
            if p['type']!='image':continue
            a,s=p['alias'],p['source_image_index'];k=(type(s).__name__,s);req(by.setdefault(a,k)==k and rev.setdefault(k,a)==a,'Ambiguous image identity')
    return [dict(alias=a,source_image_index=k[1]) for a,k in by.items()]
def select(groups,diag,loco,strict=True):
    by={(g['episode'],g['allocation'],g['qa_index']):g['group'] for g in groups};gb={g['group']:g for g in groups};req(len(by)==len(gb)==len(groups),'Duplicate groups')
    dset=set();seen=set()
    for x in diag:
        a,b=x['all_D_group'],x['all_M_group'];g,h=gb[a],gb[b];req(g['episode']==h['episode']==x['component'] and g['qa_index']==h['qa_index'] and g['capability']==h['capability']==x['capability'] and set(g['allocation'])=={'D'} and set(h['allocation'])=={'M'},'Diagnostic group mismatch');req((g['episode'],g['qa_index']) not in seen,'Duplicate diagnostic question');seen.add((g['episode'],g['qa_index']));dset.update((a,b))
    pairs={}
    for r in loco:
        k=(r['component'],r['allocation'],r['reference']);v=(r['qa_lower'],r['qa_upper']);req(k[1]!=k[2] and -1<=v[0]<=v[1]<=1 and pairs.setdefault(k,v)==v,'Physical pair mismatch')
    critical={k:v for k,v in pairs.items() if v!=(0,0)};extra=set()
    for (e,a,b),v in critical.items():
        for i in range(4):extra.update((by[e,a,i],by[e,b,i]))
    if strict:req(len(diag)==80 and len(dset)==160 and len(pairs)==58 and len(critical)==11 and len(loco)==104,'Unexpected diagnostic scope')
    return dset,extra,critical

def build(rows,groups,selected,results,gen):
    gb={g['group']:g for g in groups};by={r['episode_id']:r for r in rows};clusters={};unknown=[]
    for k in sorted(selected):
        g=gb[k];r=gen[k];q=by[g['episode']]['qa'][g['qa_index']];req(q['qa_index']==g['qa_index'] and q['capability']==g['capability'],'QA binding mismatch')
        if not r['scoreable']:
            req(results[k]['interval']==[0,1],'Unscoreable group not unknown');unknown.append(k);continue
        c=r['candidate_answer'];req(isinstance(c,str) and c.strip(),'Empty candidate');clusters.setdefault((g['episode'],g['qa_index'],c),[]).append(k)
    bind={};pack=[]
    for e,r in sorted(by.items()):
        questions=[]
        for q in r['qa']:
            qi=q['qa_index'];qid=sha(canon(['ceiling-review-question-v1',e,qi]))[:24];answers=[]
            for (ep,i,c),ks in clusters.items():
                if (ep,i)!=(e,qi):continue
                rid=sha(canon(['ceiling-review-response-v1',e,qi,c]))[:24];req(rid not in bind,'Review ID collision');bind[rid]=dict(question_id=qid,episode=e,qa_index=qi,groups=ks);answers.append(dict(review_id=rid,candidate_answer=c))
            random.Random(int(qid,16)).shuffle(answers)
            item=dict(question_id=qid,question=q['question'],reference_answer=q['answer'],candidate_responses=answers)
            if 'reference_image' in q:item['reference_image']=q['reference_image']
            questions.append(item)
        pack.append(dict(episode=e,history=r['history'],image_identity_table=identity(r['history']),questions=questions))
    req({k for v in bind.values() for k in v['groups']}|set(unknown)==selected,'Missing selected group')
    return pack,bind,unknown

def write(p,x):p.write_bytes(canon(x))
def prepare(root):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');out=root/OUT;req(not out.exists(),'Preserve existing review packet')
    for d,pin in PINS.items():verify(root/d,pin)
    groups=read(root/LOCK/'generation_plan_private.json');results=read(root/RUN/'group_results_private.json');diag=read(root/DIAG/'all_D_M_groups_private.json');loco=read(root/DIAG/'LOCO_predictions_private.json');rows=read(root/QA/'development_qa_private.json');req(len(rows)==20 and sum(len(r['qa']) for r in rows)==80 and len(groups)==len(results)==752,'Unexpected source coverage')
    dset,extra,critical=select(groups,diag,loco);sel=dset|extra;gb={g['group']:g for g in groups};gen={}
    for x in diag:
        for a,b in [('all_D_group','all_D_interval'),('all_M_group','all_M_interval')]:req(results[x[a]]['interval']==x[b],'Diagnostic interval mismatch')
    for k in sel:
        g=gb[k];d=root/RUN/'generation';i=read(d/'intents'/f'{k}.json');r=read(d/'receipts'/f'{k}.json');req(i==r['intent'] and i['cell']==k and i['request_sha256']==g['request_sha256'],'Generation receipt linkage mismatch');gen[k]=r['result']
    pack,bind,unknown=build(rows,groups,sel,results,gen)
    public=dict(version='step33_development_blinded_review_v1',rules=RULES,episodes=pack);ph=sha(canon(public));template=dict(packet_sha256=ph,reviewer='',provenance='',references=[dict(question_id=q['question_id'],status='',reason='') for e in pack for q in e['questions']],responses=[dict(review_id=a['review_id'],verdict='',reason='',image_evidence='') for e in pack for q in e['questions'] for a in q['candidate_responses']])
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'out';d.mkdir();write(d/'review_packet.json',public);write(d/'submission_template.json',template);write(d/'private_binding.json',dict(packet_sha256=ph,bindings=bind,unscoreable_groups=unknown,all_D_M_groups=sorted(dset),critical_groups=sorted(extra),critical_pairs=[dict(component=k[0],allocation=k[1],reference=k[2],interval=list(v)) for k,v in sorted(critical.items())],original_intervals={k:results[k]['interval'] for k in sorted(sel)}));z=d/'reviewer_only.zip'
        with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED) as f:
            for n in ('review_packet.json','submission_template.json'):f.write(d/n,n)
            f.writestr('reviewer_manifest.json',canon({n:digest(d/n) for n in ('review_packet.json','submission_template.json')}))
        s=dict(status='step33_development_ceiling_review_packet_ready',development_questions=80,all_D_M_generation_groups=len(dset),critical_pairs=len(critical),critical_generation_groups=len(extra),selected_unique_generation_groups=len(sel),unique_review_responses=len(bind),unscoreable_groups_preserved=len(unknown),review_packet_sha256=ph,reviewer_archive_sha256=digest(z),selection_note='All D/M pairs complete; critical transfer pairs outcome-conditioned diagnostic only; not overall judge reliability estimate.',source_manifests={str(k):v for k,v in PINS.items()},script_sha256=digest(Path(__file__)),**ZERO);write(d/'summary.json',s);write(d/'manifest.json',{p.name:digest(p) for p in sorted(d.iterdir())});pin=digest(d/'manifest.json');d.rename(out)
    print(json.dumps(s|{'review_manifest_sha256':pin,'reviewer_archive':str(out/'reviewer_only.zip')},indent=2,ensure_ascii=False))

def self_test():
    groups=[dict(group=f'{a}{i}',episode='D001',allocation=a,qa_index=i,capability=f'cap{i}') for a in ('DD','MM','LD') for i in range(4)];diag=[dict(component='D001',capability=f'cap{i}',all_D_group=f'DD{i}',all_M_group=f'MM{i}') for i in range(4)];loco=[dict(component='D001',allocation='LD',reference='DD',qa_lower=-.25,qa_upper=-.25)]*2;d,e,p=select(groups,diag,loco,False);req(len(d)==8 and len(e)==8 and len(p)==1,'Selection test');selected=d|e;rows=[dict(episode_id='D001',history=[dict(parts=[dict(type='image',alias='I1',source_image_index='source_image_2')])],qa=[dict(qa_index=i,capability=f'cap{i}',question=f'Q{i}',answer='reference') for i in range(4)])];gen={k:dict(scoreable=k!='LD3',candidate_answer='same' if k.startswith(('DD','MM')) else 'other') for k in selected};res={k:dict(interval=[0,1] if k=='LD3' else [1,1]) for k in selected};pack,bind,unk=build(rows,groups,selected,res,gen);req(len(bind)==7 and unk==['LD3'],'Dedup/unknown guard');req(all(set(a)=={'review_id','candidate_answer'} for r in pack for q in r['questions'] for a in q['candidate_responses']),'Leak');req(pack[0]['image_identity_table']==[dict(alias='I1',source_image_index='source_image_2')],'Identity');print(json.dumps(dict(status='step33_ceiling_review_self_test_passed',synthetic_generation_groups=len(selected),deduplicated_review_responses=len(bind),unknown_preserved=len(unk),selection_guard=True,blind_fields_guard=True,exact_identity=True,**ZERO),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','prepare']);p.add_argument('--root',type=Path,default=Path.cwd());a=p.parse_args();self_test() if a.action=='self-test' else prepare(a.root.resolve())
