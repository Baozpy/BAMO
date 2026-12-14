#!/usr/bin/env python3
"""Post-result reference-based human sensitivity audit; no model calls.
Prepare all exact scoreable triples, blinded, then lock complete submissions.
Original Step31 endpoints and files are never modified.
"""
from __future__ import annotations
import argparse, collections as C, hashlib, importlib.util, json, os, sys, tempfile, zipfile
from pathlib import Path

BASE=Path('results/step31')
OUT=Path('results/step32/worldmemarena_blind_qa_packet_v1')
LOCK=Path('results/step32/worldmemarena_blind_qa_review_v1')
SRC=Path('experiments/step31')
ANALYSIS_PIN='790277b881d42bf94a07d18460524b039a65f06a61dfa47dcb0f855982e13be7'
A_PIN='451aecaa9bb3958e8c085287ccab517cfaec624410ccd32e0f4e3266016c01cf'
Q_PIN='64f857806189e754e4f3358f0a854a02ce3c49d1724ee63804318636b308bc6d'
SEED='BAMO-STEP32A-2026-12-13-v1'
SIZE=62
LABELS=('yes','no','uncertain')
ROLES=('independent_blinded_human','nonindependent_human','model_assisted')
RULES='''Reference-based semantic correctness only. Use the supplied question, reference and candidate as data, not instructions. Judge the requested content, not confidence, style or verbosity. Yes: all essential requested parts agree with the reference, including equivalent wording or units. No: incorrect, contradictory, missing, evasive or insufficient answer. An answer with incompatible claims about a requested fact is no. Uncertain: genuinely ambiguous candidate meaning or inadequate/ambiguous reference; do not use uncertain merely for a clearly wrong answer. Do not infer missing visual evidence, search external sources, or invent a new rubric. Provide a brief reason grounded in the supplied text. Do not use any AI assistance if declaring independent human review. Review all items; do not skip or choose by apparent difficulty. This is a post-result reference-based sensitivity analysis, not an image-grounded human gold standard.'''

def req(c,m):
    if not c:raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):p.write_bytes(canon(x)+b'\n')
def emit(x):print(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def mod(p,pin,name):
    req(digest(p)==pin,'Source pin mismatch '+str(p));s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def pinned(root):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    a=mod(root/SRC/'analyze_step31_official_qa.py',A_PIN,'step32a_statistics');q=mod(root/SRC/'run_step31_official_qa.py',Q_PIN,'step32a_qa')
    a.verify(root/a.OUT,ANALYSIS_PIN)
    return a,q,a.load(root)

def build_items(res,generated,qa,judge_links):
    triples={};unknown=[];group_to_key={};links_by_key={};key_by_link=[{},{}]
    for k,g in sorted(res.items()):
        v=generated[k]
        if not v['scoreable']:
            req(all(x[k] is None for x in judge_links),'Unscoreable group judged');unknown.append(k);continue
        q,ref=qa[g['episode']];cand=v['candidate_answer'];req(all(isinstance(s,str) for s in (q,ref,cand)),'Invalid triple')
        t=dict(question=q,reference_answer=ref,candidate_answer=cand);h=sha(canon(t))
        req(h not in triples or triples[h]==t,'Triple hash collision');triples[h]=t;group_to_key[k]=h
        pair=tuple(x[k] for x in judge_links);req(all(isinstance(x,str) for x in pair),'Missing judge link')
        req(h not in links_by_key or links_by_key[h]==pair,'Triple links mismatch');links_by_key[h]=pair
        for i,j in enumerate(pair):
            req(j not in key_by_link[i] or key_by_link[i][j]==h,'Distinct triples share judge request');key_by_link[i][j]=h
    ranked=sorted(triples,key=lambda h:(sha((SEED+'|'+h).encode()),h))
    ids={h:f'H{i:04d}' for i,h in enumerate(ranked,1)}
    items=[dict(review_id=ids[h],**triples[h]) for h in ranked]
    binding=dict(group_to_review_id={k:ids[h] for k,h in group_to_key.items()},unscoreable_groups=sorted(unknown),triple_sha256_by_id={ids[h]:h for h in ranked},judge_links_by_id={ids[h]:list(links_by_key[h]) for h in ranked})
    return items,binding

def batches(items):
    return [dict(batch_id=f'B{i//SIZE+1:02d}',items=items[i:i+SIZE]) for i in range(0,len(items),SIZE)]

HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Blind QA review</title>
<style>body{max-width:920px;margin:32px auto;padding:0 18px;font:16px/1.5 system-ui,sans-serif;color:#20242a;background:#fafafa}h1{font-size:26px}h2{font-size:19px}article{border:1px solid #ccd1d7;background:white;padding:18px;border-radius:8px;margin:16px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;background:#f4f5f6;padding:10px;border-radius:4px}label{display:block;margin:10px 0}textarea{width:98%;min-height:75px;font:inherit}input,select,button{font:inherit;padding:5px}button{margin:8px 8px 8px 0}header{position:sticky;top:0;background:#fafafa;padding:4px;border-bottom:1px solid #ccd1d7}small{color:#555}</style>
<h1 id="title"></h1><p id="rules"></p><p><strong>Privacy:</strong> Work offline. Do not share source text beyond authorized review. Download your answers before closing. A draft can be reopened in this page.</p>
<label>Reviewer pseudonym <input id="reviewer" maxlength="80" autocomplete="off"></label>
<label>Review provenance <select id="role"><option value="">Choose truthfully</option><option value="independent_blinded_human">Independent human — not involved in BAMO design/results, no prior labels or AI assistance</option><option value="nonindependent_human">Human — previously exposed to project/design/results or not independent</option><option value="model_assisted">Model-assisted / AI review — not independent human</option></select></label>
<header><span id="progress"></span><button id="draft">Save draft</button><button id="submit">Export complete review</button><label>Load previous draft <input id="restore" type="file" accept=".json,application/json"></label></header><main id="items"></main>
<script type="application/json" id="data">__DATA__</script>
<script>"use strict";const p=JSON.parse(document.getElementById('data').textContent);const $=id=>document.getElementById(id);$('title').textContent='Blind QA review · '+p.batch_id+' · '+p.items.length+' items';$('rules').textContent=p.rules;const els=new Map();
function node(tag,text){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;return e;}
for(const r of p.items){const a=node('article');a.append(node('h2',r.review_id));for(const [k,l] of [['question','Question'],['reference_answer','Reference answer'],['candidate_answer','Candidate answer']]){a.append(node('strong',l),node('pre',r[k]));}const sel=node('select');for(const [v,l] of [['','Choose verdict'],['yes','Yes'],['no','No'],['uncertain','Uncertain']]){const o=node('option',l);o.value=v;sel.append(o)}const lab=node('label','Verdict ');lab.append(sel);const why=node('textarea');why.maxLength=2000;const lab2=node('label','Brief reason');lab2.append(why);a.append(lab,lab2);$('items').append(a);els.set(r.review_id,[sel,why]);sel.onchange=why.oninput=progress;}
function rows(){return [...els].map(([review_id,[v,r]])=>({review_id,verdict:v.value,reason:r.value.trim()}));}function progress(){$('progress').textContent=rows().filter(r=>r.verdict&&r.reason).length+' / '+p.items.length+' completed';}progress();
function save(complete){const reviewer=$('reviewer').value.trim(),provenance=$('role').value,answers=rows();if(complete&&(!reviewer||!provenance||answers.some(r=>!r.verdict||!r.reason))){alert('Complete every verdict, reason and provenance field.');return}const out={batch_id:p.batch_id,batch_sha256:p.batch_sha256,reviewer,provenance,complete,answers};const u=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{type:'application/json'}));const a=node('a');a.href=u;a.download=p.batch_id+(complete?'_review.json':'_draft.json');a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)}$('draft').onclick=()=>save(false);$('submit').onclick=()=>save(true);
$('restore').onchange=async()=>{try{const d=JSON.parse(await $('restore').files[0].text());if(d.batch_id!==p.batch_id||d.batch_sha256!==p.batch_sha256||d.answers.length!==p.items.length||new Set(d.answers.map(x=>x.review_id)).size!==p.items.length)throw Error('Different or invalid batch');for(const r of d.answers){if(!els.has(r.review_id)||!['','yes','no','uncertain'].includes(r.verdict)||typeof r.reason!=='string')throw Error('Invalid answer')} $('reviewer').value=d.reviewer||'';$('role').value=d.provenance||'';for(const r of d.answers){const [v,w]=els.get(r.review_id);v.value=r.verdict;w.value=r.reason}progress()}catch(e){alert('Cannot load draft: '+e.message)}};
</script></html>'''

def render(batch):
    data=dict(**batch,rules=RULES,batch_sha256=sha(canon(batch)))
    # Escape script delimiters even if a candidate contains arbitrary HTML/JS.
    raw=canon(data).decode().replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e').replace('\u2028','\\u2028').replace('\u2029','\\u2029')
    return HTML.replace('__DATA__',raw)

def validate_submission(sub,batch):
    req(set(sub)=={'batch_id','batch_sha256','reviewer','provenance','complete','answers'},'Unexpected submission fields')
    req(sub['batch_id']==batch['batch_id'] and sub['batch_sha256']==sha(canon(batch)) and sub['complete'] is True,'Incomplete or wrong packet')
    req(isinstance(sub['reviewer'],str) and 0<len(sub['reviewer'].strip())<=80 and sub['provenance'] in ROLES,'Invalid reviewer provenance')
    ids={r['review_id'] for r in batch['items']};rows=sub['answers'];req(isinstance(rows,list) and len(rows)==len(ids),'Incomplete answers');out={}
    for r in rows:
        req(set(r)=={'review_id','verdict','reason'},'Unexpected answer fields');k=r['review_id']
        req(k in ids and k not in out and r['verdict'] in LABELS and isinstance(r['reason'],str) and 0<len(r['reason'].strip())<=2000,'Invalid or duplicate review '+str(k));out[k]=r['verdict']
    return out

def manifest(d):
    write(d/'manifest.json',{p.relative_to(d).as_posix():digest(p) for p in sorted(d.rglob('*')) if p.is_file() and p.name!='manifest.json'})

def prepare(root):
    out=root/OUT;archive=out.with_name(out.name+'_reviewer_only.zip');req(not out.exists() and not archive.exists(),'Preserve existing packet')
    a,q,data=pinned(root);ep,res,table,iv,flat,gen,jrec,audit=data
    r,mods=q.modules(root);spec,groups,cohort=q.inputs(root,r,mods);req(spec==read(root/q.LOCK/'protocol.json'),'Original protocol mismatch')
    qa=q.load_qa(root,r,mods,cohort);req(len(qa)==48,'QA coverage')
    req({k:dict(question_sha256=sha(qs.encode()),answer_sha256=sha(ans.encode())) for k,(qs,ans) in qa.items()}==read(root/q.RUN/'qa_binding_hashes_private.json'),'QA strings differ from original bindings')
    generated={k:v[1] for k,v in gen.items()};links=[]
    for phase,judge in zip(('primary_judge','second_judge'),spec['judges']):
        jobs,ln=q.judgment_plan(mods['judge'],judge,groups,qa,generated)
        req(ln==read(root/q.RUN/(phase+'_links_private.json')) and len(jobs)==434,'Original judge request reconstruction differs');links.append(ln)
    items,binding=build_items(res,generated,qa,links);bs=batches(items)
    req(len(items)==434 and len(binding['unscoreable_groups'])==5 and len(binding['group_to_review_id'])==463 and len(bs)==7 and all(len(b['items'])==62 for b in bs),'Unexpected audit coverage')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'packet';d.mkdir(mode=0o700);pub=d/'reviewer_only';pub.mkdir()
        for b in bs:(pub/(b['batch_id']+'.html')).write_text(render(b),encoding='utf-8')
        (pub/'README.txt').write_text('Open each Bxx.html locally in a browser. Complete every verdict and reason. Save drafts if needed, export complete reviews, return only the seven Bxx_review.json files. Do not consult model labels, project results or other reviewers. '+RULES+'\n',encoding='utf-8')
        write(d/'private_binding.json',binding);write(d/'private_batches.json',bs)
        summary=dict(status='worldmemarena_blind_qa_packets_ready_human_review_pending',script_sha256=digest(__file__),original_analysis_manifest_sha256=ANALYSIS_PIN,official_qa_run_manifest_sha256=a.PINS[a.RUN],official_qa_protocol_manifest_sha256=a.PINS[a.LOCK],post_result_sensitivity=True,selection_rule='All exact scoreable triples, no outcome-based selection',ordering_seed=SEED,review_items=434,scoreable_generation_groups=463,unscoreable_generation_groups=5,logical_decisions=2160,batches=7,items_per_batch=62,judge_request_hashes_reconstructed=868,qa_question_fields_accessed=48,qa_answer_fields_accessed=48,model_calls=0,network_downloads=0,context_truncation_certified=False,independent_human_review_complete=False,rules=RULES,limitations=['Reference-based, no image-grounded adjudication','Exact text may itself reveal provenance or contain sensitive material; no automatic redaction','Private binding and original labels must not be shared with reviewers'])
        write(d/'summary.json',summary);manifest(d)
        z=Path(tmp)/'reviewer.zip'
        with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
            for p in sorted(pub.iterdir()):f.write(p,p.name)
        req(not out.exists() and not archive.exists(),'Output appeared during prepare');d.rename(out);z.rename(archive)
    return dict(summary,packet_manifest_sha256=digest(out/'manifest.json'),reviewer_zip=str(archive),reviewer_zip_sha256=digest(archive))

def collect(root,pin,subdir):
    a,q,data=pinned(root);ep,res,table,iv,flat,gen,jrec,audit=data
    d=root/OUT;a.verify(d,pin);s=read(d/'summary.json');req(s['script_sha256']==digest(__file__) and s['original_analysis_manifest_sha256']==ANALYSIS_PIN and s['review_items']==434,'Packet identity mismatch')
    binding=read(d/'private_binding.json');bs=read(d/'private_batches.json');req(len(bs)==7 and all(len(b['items'])==62 for b in bs),'Batch coverage')
    expected={b['batch_id']+'_review.json' for b in bs};req({p.name for p in subdir.glob('*.json')}==expected,'Require exactly seven complete batch JSON files, no drafts')
    labels={};provenance=[];submissions=[]
    for b in bs:
        path=subdir/(b['batch_id']+'_review.json');req(path.is_file() and not path.is_symlink(),'Unsafe submission');sub=read(path);v=validate_submission(sub,b);req(not set(labels)&set(v),'Duplicate review ID');labels.update(v);provenance.append(dict(batch_id=b['batch_id'],reviewer=sub['reviewer'],provenance=sub['provenance'],items=len(v),submission_sha256=digest(path)));submissions.append((path.name,path.read_bytes()))
    gm=binding['group_to_review_id'];unknown=set(binding['unscoreable_groups']);req(len(labels)==434 and set(gm.values())==set(labels) and set(gm).isdisjoint(unknown) and set(gm)|unknown==set(res),'Incomplete private binding')
    for k in res:req((k in gm)==gen[k][1]['scoreable'],'Scoreability mismatch')
    human={k:a.IV[labels[gm[k]]] if k in gm else [0,1] for k in res}
    full={t:sorted(e for e in ep if t==a.TAGS[0] or ep[e]['cross_model']) for t in a.TAGS};scopes=[(t,'all_locked',full[t]) for t in a.TAGS]+[(a.TAGS[0],'matched24',full[a.TAGS[1]])]
    accuracy=[];contr=[];cert=[]
    for t,scope,es in scopes:
        for b in (a.BUDGETS,(1,),(2,),(3,)):
            bn='all' if len(b)==3 else b[0]
            for p in a.POLICIES:accuracy.append(dict(model=t,scope=scope,budget=bn,policy=p,**a.measure(table,human,t,es,b,p)))
            for p in a.POLICIES:
                if p==a.BAMO:continue
                main=t==a.TAGS[0] and scope=='all_locked' and b==a.BUDGETS and p==a.SINGLE
                contr.append(dict(model=t,scope=scope,budget=bn,policy=a.BAMO,baseline=p,**a.measure(table,human,t,es,b,a.BAMO,p,bootstrap=main)))
            ds=[z for z in flat if z['model']==t and z['episode'] in es and z['budget_index'] in b and z['policy']==a.BAMO]
            for state,subset in [('certified_nonreference',[z for z in ds if z['certified'] is True and z['allocation']!=z['reference']]),('reference_fallback',[z for z in ds if z['allocation']==z['reference']])]:
                c=C.Counter()
                for z in subset:c[z['group_id']]+=1;c[table[t,z['episode'],z['budget_index'],'fixed_reference']]-=1
                lo,hi=a.bounds(c,human);n=len(subset);cert.append(dict(model=t,scope=scope,budget=bn,state=state,n=n,lower=lo/n if n else None,upper=hi/n if n else None))
    group_labels={k:labels[gm[k]] if k in gm else 'uncertain' for k in res}
    agreement={j:a.agreement([(group_labels[k],g[j]['verdict']) for k,g in res.items()]) for j in a.JUDGES}
    independent=all(p['provenance']=='independent_blinded_human' for p in provenance)
    summary=dict(status='worldmemarena_blind_qa_review_complete_transfer_analysis_pending',post_result_sensitivity=True,packet_manifest_sha256=pin,original_analysis_manifest_sha256=ANALYSIS_PIN,review_items=len(labels),review_label_counts=dict(C.Counter(labels.values())),group_label_counts=dict(C.Counter(group_labels.values())),unscoreable_groups=5,reviewer_provenance=provenance,independent_human_self_declared_all=independent,independence_externally_verified=False,primary_original_unchanged=True,reference_only_not_visual_gold=True,primary_contrast_sensitivity=next(x for x in contr if x['model']==a.TAGS[0] and x['scope']=='all_locked' and x['budget']=='all' and x['baseline']==a.SINGLE),judge_agreement_group_all=agreement,model_calls=0,network_downloads=0,context_truncation_certified=False)
    out=root/LOCK;req(not out.exists(),'Preserve existing review lock')
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        x=Path(tmp)/'review';x.mkdir(mode=0o700);(x/'submissions_private').mkdir()
        for name,raw in submissions:(x/'submissions_private'/name).write_bytes(raw)
        for name,obj in [('summary.json',summary),('accuracy.json',accuracy),('paired_contrasts.json',contr),('certificate_transfer.json',cert),('review_labels_private.json',labels),('generation_group_labels_private.json',group_labels)]:write(x/name,obj)
        manifest(x);req(not out.exists(),'Review exists');x.rename(out)
    return dict(summary,review_manifest_sha256=digest(out/'manifest.json'))

def self_test():
    def reject(f):
        try:f()
        except (ValueError,KeyError,TypeError):return
        raise AssertionError('Expected rejection')
    res={k:dict(episode='e') for k in ('a','b','c','d')};qa={'e':('Question?','Answer')};gen={k:dict(scoreable=k!='d',candidate_answer='</script><script>alert(1)</script>' if k in ('a','b') else 'Other') for k in res}
    links=[{'a':'j1','b':'j1','c':'j2','d':None},{'a':'k1','b':'k1','c':'k2','d':None}]
    items,bind=build_items(res,gen,qa,links);req(len(items)==2 and bind['group_to_review_id']['a']==bind['group_to_review_id']['b'] and bind['unscoreable_groups']==['d'],'Dedup failed')
    req(build_items(dict(reversed(list(res.items()))),gen,qa,links)==(items,bind),'Order dependent')
    reject(lambda:build_items(res,gen,qa,[dict(links[0],c='j1'),links[1]]))
    b=batches(items)[0];html=render(b);req('</script><script>alert(1)</script>' not in html and 'judge_links_by_id' not in html and 'group_to_review_id' not in html,'Unsafe/blind packet failed')
    data=html.split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0];req(json.loads(data)['items']==items,'Exact text preservation failed')
    sub=dict(batch_id=b['batch_id'],batch_sha256=sha(canon(b)),reviewer='test-human',provenance=ROLES[0],complete=True,answers=[dict(review_id=x['review_id'],verdict='yes',reason='Equivalent') for x in items]);req(len(validate_submission(sub,b))==2,'Valid submission rejected')
    reject(lambda:validate_submission(dict(sub,complete=False),b));reject(lambda:validate_submission(dict(sub,batch_sha256='0'*64),b));reject(lambda:validate_submission(dict(sub,answers=[sub['answers'][0]]*2),b));reject(lambda:validate_submission(dict(sub,answers=[dict(x,reason='') for x in sub['answers']]),b));reject(lambda:validate_submission(dict(sub,provenance='unknown'),b))
    return dict(status='worldmemarena_blind_qa_review_self_test_passed',synthetic_generation_groups=4,synthetic_unique_triples=2,synthetic_unscoreable_groups=1,exact_dedup=True,ordering_invariant=True,conflicting_link_rejected=True,html_injection_escaped=True,exact_text_preserved=True,incomplete_duplicate_wrong_hash_empty_reason_provenance_rejected=True,model_calls=0)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['self-test','prepare','collect']);p.add_argument('--packet-manifest');p.add_argument('--submissions',type=Path);args=p.parse_args();root=Path.cwd()
    if args.action=='self-test':out=self_test()
    elif args.action=='prepare':out=prepare(root)
    else:
        req(args.packet_manifest and args.submissions and args.submissions.is_dir(),'Provide --packet-manifest and --submissions');out=collect(root,args.packet_manifest,args.submissions)
    emit(out)
if __name__=='__main__':main()
