#!/usr/bin/env python3
"""H4: blinded, local semantic review of complete history-only V2 pilot batches.
No target QA, target rewards, inference calls, or automatic semantic approval.
"""
import argparse
import base64
import csv
import hashlib
import html
import json
from pathlib import Path
import random
import tempfile
from collections import Counter

import generate_history_probes_v2 as gen

PROTOCOL = 'bamo-history-probe-semantic-audit-v1'
CRITERIA = {
    'question_valid': 'Question is standalone, unambiguous, history-specific, and does not disclose its answer.',
    'answer_correct': 'Reference answer is correct given the complete historical text and original images, without external facts.',
    'scoring_key_valid': 'Scoring keys identify the essential answer content without misleading omissions or unrelated terms.',
    'evidence_grounded': 'Every quoted span or claimed visual observation actually appears in its referenced source.',
    'groups_sufficient': 'Each proposed evidence group independently supports the complete answer; do not rely on other history.',
    'members_necessary': 'Within each group, each member contributes necessary evidence; no redundant member or artificial conjunction.',
}
CHOICES = ('yes', 'no', 'uncertain')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def esc(x):
    return html.escape(str(x), quote=True)


def validate_inputs(bundle, runs):
    histories, hc = gen.load_bundle(bundle)
    episodes = {e['episode_alias']: e for e in histories}
    all_probes, manifests, ledgers = [], [], []
    settings = None
    seen = set()
    expected_aliases = None
    for run in runs:
        cfg = load(run/'config.json')
        require(cfg['protocol']==gen.PROTOCOL, 'Unexpected generation protocol')
        require(cfg['input_histories_sha256']==hc['histories_sha256'], 'Different history bundle')
        require(cfg['script_sha256']==sha(Path(gen.__file__).read_bytes()), 'Generator source differs from run')
        keys = ('model','model_digest','context','max_tokens','temperature','seed','think','probes_per_method','max_span_chars','script_sha256')
        current = {k:cfg[k] for k in keys}
        require(settings is None or current==settings, 'Generator settings differ across methods')
        settings = current
        aliases = cfg['episode_aliases']
        require(bool(aliases) and len(set(aliases))==len(aliases) and set(aliases)<=set(episodes), 'Invalid episode list')
        require(expected_aliases is None or aliases==expected_aliases, 'Episode lists differ across runs')
        expected_aliases = aliases
        require(set(cfg['methods'])<=set(gen.METHODS) and len(set(cfg['methods']))==len(cfg['methods']), 'Invalid methods')
        k=cfg['probes_per_method']
        ledger=load(run/'call_ledger.json')
        expected={(alias,m) for alias in aliases for m in cfg['methods']}
        require(len(ledger)==len(expected) and {(r['episode_alias'],r['method']) for r in ledger}==expected, 'Ledger inventory differs')
        require(load(run/'validation_errors.json')==[], 'Run contains structural errors; not a complete pilot')
        saved=load(run/'probes.json'); reconstructed=[]
        for row in ledger:
            alias,m=row['episode_alias'],row['method']; key=f'{alias}_{m}'
            require((alias,m) not in seen, 'Duplicate episode/method across runs'); seen.add((alias,m))
            require(row['status']=='structural_pass' and row['accepted']==row['requested']==k, 'Incomplete batch')
            ep=episodes[alias]; units,h=gen.catalog(ep)
            require(load(run/'catalogs'/f'{alias}.json')==units, 'Evidence catalog mismatch')
            prompt=(run/'prompts'/f'{key}.txt').read_bytes(); schema=(run/'schemas'/f'{key}.json').read_bytes()
            require(sha(prompt)==row['prompt_sha256'] and sha(schema)==row['schema_sha256'], 'Prompt/schema hash mismatch')
            require(prompt.decode()==gen.make_prompt(ep,units,h,m,k) and json.loads(schema)==gen.schema_for(ep,units,m,k), 'Prompt/schema reconstruction mismatch')
            res=load(run/'raw'/f'{key}.json')
            require(res.get('done') is True and res.get('done_reason')!='length', 'Incomplete raw response')
            probes,errors=gen.validate_batch(json.loads(res['message']['content']),ep,units,m,k)
            require(not errors and len(probes)==k,'Raw response failed reconstruction')
            reconstructed.extend(probes)
            ledgers.append(row)
        require(len(saved)==len(reconstructed) and sorted(saved,key=lambda x:x['probe_id'])==sorted(reconstructed,key=lambda x:x['probe_id']), 'Saved probes differ from raw responses')
        all_probes.extend(saved)
        manifests.append({'run':str(run),'config_sha256':sha((run/'config.json').read_bytes()),'probes_sha256':sha((run/'probes.json').read_bytes()),'ledger_sha256':sha((run/'call_ledger.json').read_bytes())})
    require(seen=={(e,m) for e in expected_aliases for m in gen.METHODS},'All three methods must be present for each episode')
    require(len({p['probe_id'] for p in all_probes})==len(all_probes),'Duplicate probes')
    selected={alias:episodes[alias] for alias in expected_aliases}
    return selected, all_probes, settings, manifests, ledgers, hc


def blind(probes, seed=2026):
    ordered=sorted(probes,key=lambda p:p['probe_id']); random.Random(seed).shuffle(ordered)
    fields=('episode_alias','question','reference_answer','scoring_key','evidence','evidence_groups','dependency')
    records=[]; mapping=[]
    for i,p in enumerate(ordered,1):
        rid=f'P{i:03d}'
        records.append(dict(review_id=rid,**{k:p[k] for k in fields}))
        mapping.append(dict(review_id=rid,probe_id=p['probe_id'],method=p['method'],episode_alias=p['episode_alias'],dependency=p['dependency']))
    return records,mapping


def image_html(bundle,ep):
    result={}; root=bundle.resolve()
    for im in ep['images']:
        require(im['asset'] is not None,'Missing image')
        path=(root/im['asset']).resolve(); require(path.is_relative_to(root),'Image escapes bundle')
        data=path.read_bytes(); require(len(data)==im['bytes'] and sha(data)==im['sha256'],'Image hash mismatch')
        mime={'.jpg':'image/jpeg','.png':'image/png','.webp':'image/webp'}.get(path.suffix.lower())
        require(mime is not None,'Unsupported image format')
        iid=im['image_id']; b64=base64.b64encode(data).decode('ascii')
        result[iid]=f'<figure id="{esc(ep["episode_alias"]+"-"+iid)}"><figcaption>{esc(iid)} · {esc(", ".join(im["round_ids"]))}</figcaption><a href="data:{mime};base64,{b64}" target="_blank" rel="noopener"><img loading="lazy" src="data:{mime};base64,{b64}" alt="{esc(iid)}"></a></figure>'
    return result


def render(bundle, episodes, records, packet_id):
    chunks=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BAMO · Blinded semantic review</title><style>
body{font:16px/1.55 system-ui,sans-serif;max-width:1050px;margin:28px auto;padding:0 18px;color:#202124;background:#f7f8fa}article,details,.intro{background:white;border:1px solid #d9dde3;border-radius:10px;padding:18px;margin:15px 0}h1,h2,h3{line-height:1.25}h2{margin-top:0}p{margin:8px 0}pre{white-space:pre-wrap;font:inherit;margin:8px 0}figure{display:inline-block;vertical-align:top;margin:6px;max-width:47%}img{max-width:100%;max-height:340px;object-fit:contain}fieldset{margin:10px 0;padding:10px;border:1px solid #ddd}select,textarea,button,input{font:inherit}select{min-width:150px}textarea{width:98%;min-height:65px}button{padding:10px 16px;cursor:pointer}code{overflow-wrap:anywhere}.bar{position:sticky;bottom:0;background:white;border:1px solid #ccc;padding:10px}label{display:block}a{color:#245a8d}small{color:#555}</style><body><h1>BAMO · Blinded semantic review</h1><div class="intro"><p>Review each probe independently. Methods are hidden, although question structure may suggest a method. Inspect the full historical session and original images. Do not use benchmark questions, external facts, or model-generated judgments.</p><p><b>Yes</b> = criterion met; <b>No</b> = criterion not met; <b>Uncertain</b> = insufficient confidence. A probe passes only if all six are Yes. For a singleton, necessity means the cited evidence is relevant and needed to support the answer. For OR, check every alternative group separately. Necessity is a human judgment within each claimed group, not proof that there is no other sufficient evidence anywhere.</p><p>Review original image content, not the low-resolution allocation payload. Actual recoverability and causal dependencies require later model experiments.</p><label>Reviewer ID (nonempty alias) <input id="reviewer" placeholder="reviewer01"></label><p>Keep this page open until exporting. You may export a draft and import it later. No network calls.</p><input type="file" id="import" accept="application/json"></div>''']
    for alias,ep in episodes.items():
        chunks.append(f'<details id="history-{esc(alias)}"><summary><b>{esc(alias)} · Full historical context</b></summary>')
        for r in ep['rounds']:
            chunks.append(f'<h3>{esc(r["round_id"])}</h3><pre><b>User:</b> {esc(r["user"])}</pre><pre><b>Assistant:</b> {esc(r["assistant"])}</pre><p>Images: {esc(", ".join(r["image_ids"]) or "none")}</p>')
        chunks.extend(image_html(bundle,ep).values()); chunks.append('</details>')
    for p in records:
        rid=p['review_id']; alias=p['episode_alias']
        chunks.append(f'<article data-id="{esc(rid)}"><h2>{esc(rid)} · {esc(alias)}</h2><p><a href="#history-{esc(alias)}" onclick="document.getElementById(\'history-{esc(alias)}\').open=true">View full history and images</a></p><h3>Question</h3><p>{esc(p["question"])}</p><h3>Reference answer</h3><p>{esc(p["reference_answer"])}</p><p><b>Scoring key:</b> {esc(json.dumps(p["scoring_key"],ensure_ascii=False))}</p><h3>Claimed evidence</h3>')
        for e in p['evidence']:
            sid=e['source_id']; kind='Exact text span' if 'start' in e else 'Model-claimed visual detail'
            link=f' <a href="#{esc(alias+"-"+sid)}" onclick="document.getElementById(\'history-{esc(alias)}\').open=true">View original image</a>' if 'start' not in e else ''
            chunks.append(f'<p><code>{esc(e["unit_id"])}</code> · {kind}{link}</p><pre>{esc(e["support"])}</pre>')
        dnf=' OR '.join('('+' AND '.join(g)+')' for g in p['evidence_groups'])
        chunks.append(f'<p><b>Claimed dependency:</b> {esc(p["dependency"])} · {esc(dnf)}</p>')
        for key,label in CRITERIA.items():
            chunks.append(f'<fieldset><legend>{esc(label)}</legend><select data-criterion="{key}" aria-label="{key}"><option value="">Not reviewed</option><option value="yes">Yes</option><option value="no">No</option><option value="uncertain">Uncertain</option></select></fieldset>')
        chunks.append('<label>Notes (required if any answer is No or Uncertain)<textarea data-notes></textarea></label></article>')
    chunks.append('''<div class="bar"><span id="progress"></span> <button id="draft">Export draft</button> <button id="finish">Export completed review</button></div><script>''')
    chunks.append('const packetId='+json.dumps(packet_id)+'; const criteria='+json.dumps(list(CRITERIA))+';')
    chunks.append('''const cards=[...document.querySelectorAll('article[data-id]')];
function collect(){return cards.map(c=>({review_id:c.dataset.id,judgments:Object.fromEntries(criteria.map(k=>[k,c.querySelector('[data-criterion="'+k+'"]').value])),notes:c.querySelector('[data-notes]').value.trim()}));}
function complete(r){return criteria.every(k=>['yes','no','uncertain'].includes(r.judgments[k]))&&(!criteria.some(k=>r.judgments[k]!=='yes')||r.notes.length>0);}
function update(){document.querySelector('#progress').textContent=collect().filter(complete).length+'/'+cards.length+' reviewed';}
function save(final){const rows=collect(),reviewer=document.querySelector('#reviewer').value.trim();if(final&&(!reviewer||!rows.every(complete))){alert('Enter reviewer ID, complete all criteria, and explain every No or Uncertain.');return;}const out={protocol:'bamo-history-probe-semantic-audit-v1',packet_id:packetId,reviewer,completed:final,rows};const u=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)+'\\n'],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download=final?'review_decisions.json':'review_draft.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);}
document.querySelector('#draft').onclick=()=>save(false);document.querySelector('#finish').onclick=()=>save(true);document.addEventListener('input',update);document.addEventListener('change',update);
document.querySelector('#import').onchange=async e=>{try{const d=JSON.parse(await e.target.files[0].text());if(d.packet_id!==packetId||d.protocol!=='bamo-history-probe-semantic-audit-v1'||!Array.isArray(d.rows)||d.rows.length!==cards.length||new Set(d.rows.map(r=>r.review_id)).size!==cards.length)throw Error('Wrong review packet');const byId=new Map(d.rows.map(r=>[r.review_id,r]));for(const c of cards){const r=byId.get(c.dataset.id);if(!r||!criteria.every(k=>['','yes','no','uncertain'].includes(r.judgments[k])))throw Error('Invalid review rows');}document.querySelector('#reviewer').value=d.reviewer||'';for(const c of cards){const r=byId.get(c.dataset.id);for(const k of criteria)c.querySelector('[data-criterion="'+k+'"]').value=r.judgments[k];c.querySelector('[data-notes]').value=r.notes||'';}update();}catch(err){alert(err.message);}};update();</script></body></html>''')
    return '\n'.join(chunks)


def prepare(bundle,runs,out):
    require(not out.exists(),'Refusing to overwrite review packet')
    episodes,probes,settings,sources,ledger,hc=validate_inputs(bundle,runs)
    records,mapping=blind(probes)
    pid=sha(canonical({'records':records,'mapping':mapping,'criteria':CRITERIA,'history':hc['histories_sha256'],'sources':sources}))
    page=render(bundle,episodes,records,pid)
    out.mkdir(parents=True)
    dump(out/'blinded_probes.json',records); dump(out/'private_mapping.json',mapping)
    (out/'review.html').write_text(page,encoding='utf-8')
    dump(out/'manifest.json',{'protocol':PROTOCOL,'packet_id':pid,'criteria':CRITERIA,'history_sha256':hc['histories_sha256'],'sources':sources,'generator_settings':settings,'review_seed':2026,'episode_count':len(episodes),'probe_count':len(records),'blinded_sha256':sha((out/'blinded_probes.json').read_bytes()),'mapping_sha256':sha((out/'private_mapping.json').read_bytes()),'html_sha256':sha((out/'review.html').read_bytes()),'scope':'development-only; human semantic assessment, not causal dependency verification'})
    print(f'Prepared {len(records)} blinded probes across {len(episodes)} episode(s); no model calls.')
    print('Open:',out/'review.html')
    print('Keep private_mapping.json closed until review is complete.')


def adjudicate(packet,decisions,out):
    require(not out.exists(),'Refusing to overwrite audit results')
    manifest=load(packet/'manifest.json'); records=load(packet/'blinded_probes.json'); mapping=load(packet/'private_mapping.json')
    require(manifest['protocol']==PROTOCOL and manifest['criteria']==CRITERIA,'Wrong audit protocol')
    for fn,key in [('blinded_probes.json','blinded_sha256'),('private_mapping.json','mapping_sha256'),('review.html','html_sha256')]:
        require(sha((packet/fn).read_bytes())==manifest[key],f'Packet changed: {fn}')
    pid=sha(canonical({'records':records,'mapping':mapping,'criteria':CRITERIA,'history':manifest['history_sha256'],'sources':manifest['sources']}))
    d=load(decisions); require(d['protocol']==PROTOCOL and d['packet_id']==pid==manifest['packet_id'],'Wrong decision packet')
    require(d['completed'] is True and isinstance(d['reviewer'],str) and d['reviewer'].strip(),'Review not completed')
    byid={r['review_id']:r for r in d['rows']}; expected={m['review_id'] for m in mapping}
    require(len(byid)==len(d['rows'])==len(expected) and set(byid)==expected,'Review inventory differs')
    rows=[]
    for m in mapping:
        r=byid[m['review_id']]; j=r['judgments']; notes=r['notes']
        require(set(j)==set(CRITERIA) and all(v in CHOICES for v in j.values()),'Missing/invalid judgments')
        require(isinstance(notes,str) and (all(v=='yes' for v in j.values()) or notes.strip()),'Explain non-Yes decisions')
        status='pass' if all(v=='yes' for v in j.values()) else 'fail' if 'no' in j.values() else 'uncertain'
        rows.append(dict(**m,**j,semantic_status=status,notes=notes))
    summary=[]
    for method in gen.METHODS:
        subset=[r for r in rows if r['method']==method]; counts=Counter(r['semantic_status'] for r in subset)
        summary.append(dict(method=method,requested=len(subset),passed=counts['pass'],failed=counts['fail'],uncertain=counts['uncertain'],pass_fraction=counts['pass']/len(subset),criterion_no={k:sum(r[k]=='no' for r in subset) for k in CRITERIA},criterion_uncertain={k:sum(r[k]=='uncertain' for r in subset) for k in CRITERIA},dependency_counts=dict(Counter(r['dependency'] for r in subset)),passed_dependency_counts=dict(Counter(r['dependency'] for r in subset if r['semantic_status']=='pass'))))
    out.mkdir(parents=True)
    with (out/'review_results.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    dump(out/'summary.json',summary)
    dump(out/'config.json',{'protocol':PROTOCOL,'packet_id':pid,'reviewer':d['reviewer'],'decisions_sha256':sha(decisions.read_bytes()),'all_probes_pass':all(r['semantic_status']=='pass' for r in rows),'scope':'single-reviewer development audit; no automatic repairs or selection of replacement probes'})
    for s in summary: print(f'{s["method"]}: semantic_pass={s["passed"]}/{s["requested"]} fail={s["failed"]} uncertain={s["uncertain"]}; dependencies={s["dependency_counts"]}')
    print('All-probe gate:', 'PASS' if all(r['semantic_status']=='pass' for r in rows) else 'NOT PASSED; inspect failures before matched reward experiment')
    print('Saved:',out)


def self_test():
    # Exercise the real V2 data contract with synthetic complete batches.
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); bundle=root/'bundle'; bundle.mkdir()
        ep={'episode_alias':'ep01','rounds':[{'round_id':'r001','user':'I own a red bicycle.','assistant':'Understood.','image_ids':[]}],'images':[]}
        dump(bundle/'histories.json',[ep]); dump(bundle/'config.json',{'protocol':'bamo-history-only-input-v1','split':'train','episode_count':1,'histories_sha256':sha((bundle/'histories.json').read_bytes())})
        runs=[]
        for idx,methods in enumerate([['uniform_evidence'],['direct_generation','structured_evidence']]):
            run=root/f'run{idx}'; runs.append(run); run.mkdir()
            for folder in ('raw','catalogs','prompts','schemas'): (run/folder).mkdir()
            units,h=gen.catalog(ep); dump(run/'catalogs/ep01.json',units)
            dump(run/'config.json',dict(protocol=gen.PROTOCOL,input_histories_sha256=sha((bundle/'histories.json').read_bytes()),script_sha256=sha(Path(gen.__file__).read_bytes()),model='mock',model_digest='mock',context=16384,max_tokens=4096,temperature=0,seed=2026,think=False,probes_per_method=1,max_span_chars=gen.MAX_SPAN_CHARS,episode_aliases=['ep01'],methods=methods))
            ledger=[]; probes=[]
            for m in methods:
                key='ep01_'+m; prompt=gen.make_prompt(ep,units,h,m,1); schema=gen.schema_for(ep,units,m,1)
                (run/'prompts'/f'{key}.txt').write_text(prompt,encoding='utf-8'); dump(run/'schemas'/f'{key}.json',schema)
                raw={'p01':{'question':'What color is the bicycle?','reference_answer':'Red','scoring_key':['red'],'groups':[[{'unit_id':'r001:user:01','visual_detail':''}]]}}
                dump(run/'raw'/f'{key}.json',{'done':True,'done_reason':'stop','message':{'content':json.dumps(raw)}})
                got,err=gen.validate_batch(raw,ep,units,m,1); assert not err; probes+=got
                ledger.append(dict(episode_alias='ep01',method=m,status='structural_pass',requested=1,accepted=1,prompt_sha256=sha(prompt.encode()),schema_sha256=sha((run/'schemas'/f'{key}.json').read_bytes())))
            dump(run/'probes.json',probes); dump(run/'call_ledger.json',ledger); dump(run/'validation_errors.json',[])
        packet=root/'packet'; prepare(bundle,runs,packet)
        m=load(packet/'manifest.json'); records=load(packet/'blinded_probes.json')
        assert all('method' not in r and 'probe_id' not in r for r in records)
        assert all(method not in (packet/'review.html').read_text() for method in gen.METHODS)
        rows=[dict(review_id=r['review_id'],judgments={k:'yes' for k in CRITERIA},notes='') for r in records]
        rows[0]['judgments']['answer_correct']='uncertain'; rows[0]['notes']='Mock uncertainty'
        decisions=root/'review.json'; dump(decisions,dict(protocol=PROTOCOL,packet_id=m['packet_id'],reviewer='mock',completed=True,rows=rows))
        adjudicate(packet,decisions,root/'results'); s=load(root/'results/summary.json'); assert sum(x['passed'] for x in s)==2
        d=load(decisions); d['rows'][0]['notes']=''; dump(decisions,d)
        try: adjudicate(packet,decisions,root/'bad')
        except ValueError: pass
        else: raise AssertionError('Missing explanation accepted')
    print('H4 self-tests passed: reconstruction, blinding, decision validation and aggregation.')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test',action='store_true')
    sub=p.add_subparsers(dest='cmd')
    a=sub.add_parser('prepare'); a.add_argument('--input',type=Path,required=True); a.add_argument('--runs',type=Path,nargs='+',required=True); a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('summarize'); a.add_argument('--packet',type=Path,required=True); a.add_argument('--decisions',type=Path,required=True); a.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.self_test: self_test()
    elif args.cmd=='prepare': prepare(args.input,args.runs,args.output)
    elif args.cmd=='summarize': adjudicate(args.packet,args.decisions,args.output)
    else: p.error('Use prepare, summarize, or --self-test')


if __name__=='__main__': main()
