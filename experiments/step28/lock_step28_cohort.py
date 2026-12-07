#!/usr/bin/env python3
"""Step28B.1: metadata-only selection; local image-only annotation export.
No official QA text, reward calls or modifications to the frozen algorithm.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, math, sys, tempfile, zipfile
from pathlib import Path
P='bamo-step28-cohort-v1'
SEED='BAMO-STEP28-COMPONENT-2026-12-05-v1'
REPORT_PIN='132ac930a2b3d09cc78d94a2611cc352621a4525abb4d5d28116fb6e3b31d215'
MEDIA_PIN='8936270e5ef85119ea1989b4ca8a80282c96aea558019d9de76f107048be6dda'
PRE_PIN='b2c7d588411f451ed2f4af6076b7c106b776e2678755a0bcbf19fdf41022f355'
OUT=Path('results/step28/cohort_v1')
METHODS=['random','active_witness','coupled_expected_shared','exploration_only','reference_directed']
FILES={'media_summary.json','media_inventory.json','media_manifest.json','context_plan.json','context_ledger.json','context_summary.json'}
def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def enc(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def load(p):return json.loads(Path(p).read_bytes())
def save(p,x):Path(p).write_bytes(enc(x))
def pre_module(path):
    req(sha(path.read_bytes())==PRE_PIN,'Preflight script changed')
    spec=importlib.util.spec_from_file_location('step28_preflight_locked',path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def groups(rows):
    parent={r['alias']:r['alias'] for r in rows};seen={}
    def find(a):
        while parent[a]!=a:a=parent[a]
        return a
    for r in rows:
        a=r['alias']
        for k in ('original_hashes','pixel_hashes'):
            for v in r[k]:
                key=(k,v)
                if key in seen:parent[find(a)]=find(seen[key])
                else:seen[key]=a
    g=collections.defaultdict(list)
    for a in parent:g[find(a)].append(a)
    return sorted(sorted(v) for v in g.values())

def selection(rows,components):
    by={r['alias']:r for r in rows};req(len(by)==len(rows),'Duplicate alias')
    req(sorted(a for g in components for a in g)==sorted(by),'Invalid partition')
    result=[]
    for g in components:
        a=min(g,key=lambda x:(sha((SEED+'|'+by[x]['history_sha256']).encode()),x))
        r=by[a];result.append(dict(alias=a,component_members=g,component_size=len(g),selection_rank=sha((SEED+'|'+r['history_sha256']).encode()),history_sha256=r['history_sha256'],task=r['task'],trajectory_id=r['trajectory_id'],unique_images=r['unique_images'],allocations=r['allocations'],original_hashes=r['original_hashes'],pixel_hashes=r['pixel_hashes']))
    result.sort(key=lambda r:r['alias'])
    for k in ('original_hashes','pixel_hashes'):
        hs=[h for r in result for h in r[k]];req(len(hs)==len(set(hs)),'Selected content overlap '+k)
    return result

def audit(path):
    with zipfile.ZipFile(path) as z:
        req(z.testzip() is None and len(z.namelist())==7 and set(z.namelist())==FILES|{'manifest.json'},'Bad report ZIP')
        req(sha(z.read('manifest.json'))==REPORT_PIN,'Report manifest pin mismatch')
        man=json.loads(z.read('manifest.json'));req(set(man)==FILES,'Report manifest keys')
        for n,h in man.items():req(sha(z.read(n))==h,'Hash mismatch '+n)
        req(sha(z.read('media_manifest.json'))==MEDIA_PIN,'Media manifest pin')
        data={n:json.loads(z.read(n)) for n in FILES}
    rows=data['media_inventory.json'];s=data['media_summary.json'];plan=data['context_plan.json'];led=data['context_ledger.json'];cs=data['context_summary.json']
    req(len(rows)==67 and len({r['history_sha256'] for r in rows})==67 and all(r['media_eligible'] and not r['preflight_reasons'] and r['prior_overlap_count']==0 and r['equal_L_M_payload_pairs']==0 and r['eligible_question_metadata_count']==1 for r in rows),'Unexpected eligibility')
    req(s['media_eligible']==67 and s['prior_hash_union']==107 and s['qa_text_fields_used']==0 and s['reward_calls_authorized']==0,'Media scope mismatch')
    aliases=sorted(r['alias'] for r in rows);req(sorted(led)==aliases==sorted(plan['aliases']) and cs['plan']==plan,'Alias/plan mismatch')
    req(plan['preflight_manifest_sha256']==MEDIA_PIN and plan['script_sha256']==PRE_PIN and plan['num_ctx']==32768 and plan['reserve_tokens']==1536 and plan['num_predict']==1 and plan['reward_calls_authorized']==0,'Plan mismatch')
    req(cs['status']=='context_diagnostics_complete' and cs['physical_diagnostic_attempts']==67 and cs['qa_text_fields_used']==cs['reward_calls']==cs['cohort_selected']==0 and not cs['context_certified'],'Context scope mismatch')
    for a,v in led.items():req(v['status']=='measured' and v['generated_tokens']==1 and v['done_reason']=='length' and v['screening_windows']==[c for c in (8192,16384,32768) if v['prompt_tokens']+1536<=c] and 32768 in v['screening_windows'],'Diagnostic mismatch '+a)
    req(sum(v['prompt_tokens'] for v in led.values())==cs['prompt_tokens_known']==686291 and sum(v['generated_tokens'] for v in led.values())==67 and abs(sum(v['seconds'] for v in led.values())-cs['inference_seconds_known'])<1e-8,'Ledger totals')
    g=groups(rows);req(g==s['eligible_image_components']==s['shared_image_components'] and len(g)==29,'Component mismatch')
    selected=selection(rows,g);req(len(selected)==29 and sum(r['unique_images'] for r in selected)==88,'Selection mismatch')
    return data,selected

def budgets_for(arms,n):
    a={r['allocation']:r['memory_bytes'] for r in arms};req(len(a)==3**n and set(a)=={''.join(x) for x in __import__('itertools').product('DLM',repeat=n)},'Incomplete lattice')
    d,l,m=(a[x*n] for x in 'DLM');req(d<l<m,'Invalid endpoint cost')
    budgets=[d+(l-d)//2,l,l+(m-l)//2];req(len(set(budgets))==3,'Repeated budget')
    # One support slot per original image. Paid anchors can be outside cap.
    anchors={(('D'*i)+k+('D'*(n-i-1)),i) for i in range(n) for k in 'DLM'}
    eligible={(arm,i) for arm,c in a.items() if c<=budgets[-1] for i in range(n)}-anchors
    extra=min(8,len(eligible));return budgets,extra,len(eligible)

def packet(path,chunk,media,pre):
    entries=[];payload={}
    for row,h in chunk:
        for im in h['images']:
            iid=im['image_id'];name=f"images/{row['alias']}__{iid}{Path(im['original_asset']).suffix}"
            b=(media/pre.safe(im['original_asset'])).read_bytes();req(sha(b)==im['sha256'] and len(b)==im['original_bytes'],'Original payload mismatch')
            req(name not in payload,'Duplicate packet entry');payload[name]=b
            entries.append(dict(slot_id=f"{row['alias']}__{iid}",episode=row['alias'],image_id=iid,image_file=name,sha256=im['sha256'],dimensions=im['original_dimensions']))
    payload['annotation_slots.json']=enc(dict(protocol=P,slots=entries,instructions='One independently verifiable atomic visual fact per image. Do not use any official QA, task category, model outputs or allocations. Return question, reference_answer, scoring_key and review status per slot. Reject rather than substitute an unverifiable fact.'))
    payload['manifest.json']=enc({k:sha(v) for k,v in payload.items()})
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in payload.items():z.writestr(k,v)
    with zipfile.ZipFile(path) as z:req(z.testzip() is None,'Packet CRC')
    return len(entries)

def lock(root,report):
    data,selected=audit(report);pre=pre_module(root/'experiments/step28/prepare_step28_history_preflight.py');pre.inputs(root)
    media=root/pre.OUT;pre.verify(media,MEDIA_PIN);req(load(media/'inventory.json')==data['media_inventory.json'] and load(media/'summary.json')==data['media_summary.json'],'Local report/media mismatch')
    for f in ('plan','ledger','summary'):req(load(root/pre.MEAS/(f+'.json'))==data['context_'+f+'.json'],'Local context mismatch '+f)
    req(not (root/pre.MEAS/'execution.lock').exists(),'Diagnostic active')
    prior,pins,counts=pre.prior_hashes(root);req(len(prior)==107 and pins==data['media_summary.json']['prior_hash_metadata_pins'],'Prior hash scope changed')
    by={r['alias']:r for r in data['media_inventory.json']};items=[];selected_by={r['alias']:r for r in selected}
    # Rebuild metadata and full cost lattice from the local pinned histories, including nonselected rows.
    for a,r in sorted(by.items()):
        h=load(media/'histories'/f'{a}.json');arms=load(media/'histories'/f'{a}_allocations.json')
        meta={k:r[k] for k in ('task','trajectory_id','history_sha256','sessions','turns','text_bytes','unique_images','image_occurrences','nonimage_occurrences','questions_count','eligible_question_metadata_count','structural_eligible','reasons')}
        rebuilt,expected=pre.inventory_entry(meta,h,prior);req({**rebuilt,'alias':a}==r and expected==arms,'History/cost mismatch '+a)
        body=pre.request_body(media,h,a);req(pre.sha(pre.canon(body))==data['context_ledger.json'][a]['request_sha256'],'Diagnostic request mismatch '+a)
        if a not in selected_by:continue
        row=selected_by[a];n=row['unique_images'];B,k,eligible=budgets_for(arms,n)
        row.update(budgets=B,budget_weights=[1/3]*3,support_slots=n,anchor_calls=3*n,adaptive_calls=k,eligible_adaptive_cells=eligible,logical_calls_per_method=3*n+k,random_seed=int(sha((SEED+'|random|'+a).encode())[:8],16))
        items.append((row,h))
    out=root/OUT;req(not out.exists(),'Output exists; preserve selection');out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'cohort';d.mkdir();packets=[]
        for i in range(0,len(items),7):
            name=f'annotation_packet_{i//7:02d}.zip';count=packet(d/name,items[i:i+7],media,pre);packets.append(dict(file=name,slots=count,sha256=sha((d/name).read_bytes())))
        anchors=sum(r['anchor_calls'] for r in selected);extra=sum(r['adaptive_calls'] for r in selected)
        protocol=dict(protocol=P,source_revision=pre.REV,report_manifest_sha256=REPORT_PIN,media_manifest_sha256=MEDIA_PIN,algorithm_lock_sha256=pre.digest(root/pre.INV/'algorithm_lock.json'),script_sha256=sha(Path(__file__).read_bytes()),selection_seed=SEED,selection_rule='One minimum SHA256(seed|history_sha256) per raw-or-RGB overlap component; no replacement after annotation gate.',model=pre.MODEL,model_digest=pre.DIGEST,num_ctx=32768,num_predict=512,temperature=0,seed=2026,think=False,rho=.5,reference_margin=1e-8,budget_rule='D+floor((L-D)/2), L, L+floor((M-L)/2); equal weights; D/L/M denote full quality endpoint byte costs',methods=METHODS,support_rule='One atomic fact per distinct image, all slots must pass semantic review before reward authorization; no replacement. Independent reviewer status must be recorded.',call_rule='3q paid common anchors, min(8, eligible nonanchor cells) extra per method; shared physical cache only after each method selects its own cell. Logical calls charged per method.',official_rule='Official QA isolated until ALL allocation decisions locked. Evaluate final gated and paired ungated decisions plus coverage reference, deduplicate identical allocations within episode; no full heldout oracle claim. Final scoring protocol to be locked before any reward call.',reward_calls_authorized=0,official_qa_fields_used=0,context_certified=False)
        summary=dict(status='cohort_selected_annotation_pending',episodes=len(selected),components=len(selected),support_slots=sum(r['support_slots'] for r in selected),allocations=sum(r['allocations'] for r in selected),budget_nodes=3*len(selected),common_anchor_calls=anchors,adaptive_calls_per_method=extra,total_logical_support_calls_all_methods=len(METHODS)*(anchors+extra),max_physical_support_calls_with_shared_anchors=anchors+len(METHODS)*extra,annotation_packets=packets,model_calls=0,reward_calls_authorized=0,official_qa_fields_used=0,context_certified=False)
        save(d/'protocol.json',protocol);save(d/'cohort.json',selected);save(d/'summary.json',summary);save(d/'manifest.json',{p.name:sha(p.read_bytes()) for p in sorted(d.iterdir())});d.rename(out)
    print(json.dumps(summary,indent=2))

def selftest(report):
    data,selected=audit(report);req(groups(list(reversed(data['media_inventory.json'])))==groups(data['media_inventory.json']),'Order dependence')
    req(selection(list(reversed(data['media_inventory.json'])),groups(data['media_inventory.json']))==selected,'Selection order dependence')
    import itertools
    arms=[dict(allocation=''.join(a),memory_bytes=100+sum({'D':0,'L':10,'M':30}[s] for s in a)) for a in itertools.product('DLM',repeat=2)]
    B,k,eligible=budgets_for(arms,2);req(B==[110,120,140] and k==8 and eligible==10,'Synthetic budget accounting')
    # Verify packet schema and asset hashing using a synthetic file, not a real inference.
    with tempfile.TemporaryDirectory() as t:
        d=Path(t);(d/'asset.jpg').write_bytes(b'synthetic test bytes');b=(d/'asset.jpg').read_bytes();h={'images':[dict(image_id='i001',original_asset='asset.jpg',sha256=sha(b),original_bytes=len(b),original_dimensions=[20,20])]}
        class Mock: safe=staticmethod(lambda x:x)
        req(packet(d/'p.zip',[({'alias':'brtest'},h)],d,Mock)==1,'Packet count')
        with zipfile.ZipFile(d/'p.zip') as z:
            req(set(z.namelist())=={'images/brtest__i001.jpg','annotation_slots.json','manifest.json'},'Packet fields')
            for n,v in json.loads(z.read('manifest.json')).items():req(sha(z.read(n))==v,'Packet hash')
    print(json.dumps(dict(status='self_test_passed',report_hashes=6,diagnostics=67,components=29,selected=29,slots=88,selection_order_invariant=True,synthetic_budget_check=True,synthetic_packet_check=True,model_calls=0)))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','audit','lock']);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--report',type=Path,default=None);a=p.parse_args();root=a.root.resolve();report=a.report or root/'results/step28/history_preflight_report_v1.zip'
    if a.action=='self-test':selftest(report)
    elif a.action=='audit':
        _,s=audit(report);print(json.dumps(dict(status='report_verified',episodes=len(s),images=sum(r['unique_images'] for r in s),allocations=sum(r['allocations'] for r in s),by_image_count=dict(collections.Counter(r['unique_images'] for r in s)),by_task=dict(collections.Counter(r['task'] for r in s)),aliases=[r['alias'] for r in s],model_calls=0),indent=2))
    else:lock(root,report)
if __name__=='__main__':main()
