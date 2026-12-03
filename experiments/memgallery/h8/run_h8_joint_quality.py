#!/usr/bin/env python3
"""H8e.6: full-text visual-only joint quality grid. Reuse exact prior requests.
No target QAs, no automatic retries. Prior singleton measurements are a surrogate,
not ground truth for joint allocations. D/L/M = dropped/128/512 px.
"""
import argparse, base64, collections, copy, fcntl, itertools, json, random, tempfile, time, zipfile
from pathlib import Path
import run_h8_visual_quality as v
P='bamo-h8-joint-quality-v1'
SOURCE_SCRIPT='87c1c910b56b52a3760c61a18932895b884bfb2205048a0c95516ac3122fcfc5'
SOURCE_SUMMARY='1b8da4f525b1f52b286aa95d0b869896c8950882425d73b3c33e4082e571373a'
SOURCE_PLAN='a04efb54c511aa1d75e3992077f25a8a511b3525fbd9a10011789a2180b99b52'
SOURCE_PACKET='2c8702457866d41d84ec32429e1e8a50887d0142aaeda9b7b2a43c47ab8b466a'
SOURCE_DECISIONS='c7cb54f8dcf82c62faed83a6d488f47f087281a0e470b84c88577d211e36368a'
req,sha,canon,load,save=v.req,v.sha,v.canon,v.load,v.save
IMAGES=('i001','i002','i003'); LEVELS={'D':0,'L':128,'M':512}; FIELDS=('question','reference_answer','rubric','rubric_type')

def check_scores(packet,d):
    req(d['protocol']==packet['protocol'] and d['packet_id']==packet['packet_id'] and d['reviewer'].strip(),'Decision contract')
    req(sha(canon({k:w for k,w in packet.items() if k!='packet_id'}))==packet['packet_id'],'Packet hash')
    rr={r['response_id']:r for r in d['rows']}; req(len(rr)==len(d['rows'])==len(packet['answers']) and set(rr)=={a['response_id'] for a in packet['answers']},'Score inventory')
    seen={};out={}
    for a in packet['answers']:
        rid=a['response_id'];r=rr[rid];j=r['judgments'];req(r['notes'].strip(),'Empty score note');iv=v.interval(j)
        req(a['rubric_type']!='atomic' or j['criterion_2']!='yes' or j['criterion_1']=='yes','Atomic precision rule')
        key=sha(canon({k:w for k,w in a.items() if k!='response_id'}));req(key not in seen or seen[key]==j,'Duplicate judgment conflict');seen[key]=j;out[rid]=iv
    return out,seen

def prior(audit,blind,quality,packet_path=None,decisions_path=None,summary_path=None,test=False):
    req(sha(Path(v.__file__).read_bytes())==SOURCE_SCRIPT,'Original visual runner changed')
    qp,qb=v.make_plan(audit,blind)
    if not test:
        req(sha(canon(qp))==SOURCE_PLAN,'Quality plan not identical; keep original Pillow/JPEG environment')
        req(load(quality/'plan_private.json')==qp,'Saved quality plan mismatch')
        st=v.state(quality,qp);v.check_raw(quality,st,qp)
        req(len(st['records'])==15 and all(x['status']=='answered' for x in st['records'].values()),'Incomplete quality run')
        p,mp=v.packet(qp,st);req(p==load(quality/'scoring_packet.json') and mp==load(quality/'scoring_mapping_private.json'),'Quality packet/mapping mismatch')
        d=load(quality/'score_decisions.json');s=load(quality/'summary.json')
        req(sha((quality/'summary.json').read_bytes())==SOURCE_SUMMARY,'Quality summary changed')
        # Saved JSON may differ in whitespace from the transferred decisions; compare canonical objects.
        req(p['packet_id']=='87079083d86f197afc473ada71a470a996898597bcc617819453abcddf133c69','Unexpected packet')
    else:
        # Test only: actual packet and decisions, reconstructed blind permutation,
        # not actual local raw response provenance or original encoder metadata.
        for path,h in [(packet_path,SOURCE_PACKET),(decisions_path,SOURCE_DECISIONS),(summary_path,SOURCE_SUMMARY)]: req(sha(path.read_bytes())==h,'Test input changed')
        p,d,s=load(packet_path),load(decisions_path),load(summary_path)
        ids=list(qp['order']);random.Random(20261202).shuffle(ids);mp={f'R{i:03d}':k for i,k in enumerate(ids,1)};st=None
    iv,seen=check_scores(p,d);sc={mp[r]:x for r,x in iv.items()};req(len(sc)==15 and all(x[0]==x[1] for x in sc.values()),'Quality scores not exact')
    cells={x['cell']:x for x in qp['cells']}; groups={q['query_key']:q for q in qp['groups']}; prior_rows={}
    for q in s['queries']:
        key=q['query_key'];req(q['image_id']==groups[key]['image_id'],'Quality group mismatch')
        for r in q['levels']:
            k=key+'_'+str(r['max_side']);req(sc[k]==r['reward_interval'] and r['memory_bytes']==cells[k]['memory_bytes'] and r['dimensions']==cells[k]['dimensions'],'Quality summary mismatch')
            if not test:
                sr=st['records'][k];req(all(sr[f]==r[f] for f in ('prompt_tokens','generated_tokens','seconds','status')),'Quality cost mismatch')
            prior_rows[k]=dict(source='quality',source_cell=k,reward=sc[k][0],request_sha256=cells[k]['request_sha256'],raw_sha256=st['records'][k]['raw_sha256'] if st else None,packet_id=p['packet_id'],response_id=next(i for i,a in mp.items() if a==k))
    req(s['plan_sha256']==SOURCE_PLAN and s['attempted']==s['scored']==15,'Wrong source summary')
    return qp,qb,prior_rows,seen

def build(audit,blind,quality,**kwargs):
    qp,qb,quality_rows,seen=prior(audit,blind,quality,**kwargs);groups=qp['groups']; qby={q['query_key']:q for q in groups}
    image_data={};image_meta={}
    for r in qp['cells']:
        if r['max_side'] not in (128,512):continue
        i=r['image_id']; l='L' if r['max_side']==128 else 'M';data=qb[r['cell']]['messages'][0]['images'][0]
        req(sha(base64.b64decode(data))==r['sha256'],'JPEG hash')
        if (i,l) in image_data:req(image_data[i,l]==data,'Image encoding inconsistency')
        image_data[i,l]=data;image_meta[i,l]={k:r[k] for k in ('bytes','sha256','dimensions')}
    req(len(image_data)==6,'Expected 6 image payloads')
    with zipfile.ZipFile(audit) as z:
        root='inputs/h8ep01/';j=lambda n:json.loads(z.read(n));arms=j(root+'allocations.json');text_arm=next(a for a in arms if a['allocation']=='111:DDD');text_bytes=text_arm['memory_bytes'];req(text_bytes==3951,'Text cost')
        prefix=z.read(root+'prefixes/A07.txt').decode();lines=prefix.split('\n');req(lines[1]=='Available image attachments in order: none.','Prefix contract')
        physical=j('audit/physical_rewards.json');old={r['request_sha256']:r for r in physical if r['query_key'] in qby and r['arm_id'] in {a['arm_id'] for a in arms if a['retained_rounds']==22}}
        req(len(old)==25,'Expected 25 distinct prior full-text visual requests')
        # Include old blind judgments to detect exact repeated answer conflicts in future batches.
        for n in z.namelist():
            if n.startswith('collection/') and n.endswith('/scoring_packet.json'):
                p=j(n);dn=n.rsplit('/',1)[0]+'/score_decisions.json'
                if dn in z.namelist():
                    _,ss=check_scores(p,j(dn))
                    for k,w in ss.items():req(k not in seen or seen[k]==w,'Prior score conflict');seen[k]=w
    existing=dict(old);existing.update({r['request_sha256']:r for k,r in quality_rows.items() if k.endswith('_512')})
    cells=[];bodies={};reused={};alloc=[]
    for st in map(''.join,itertools.product('DLM',repeat=3)):
        present=[i for i,l in zip(IMAGES,st) if l!='D'];ls=lines.copy();ls[1]='Available image attachments in order: '+('; '.join(f'attachment {k} = {i}' for k,i in enumerate(present,1))+'.' if present else 'none.');pre='\n'.join(ls)
        ib=sum(image_meta[i,l]['bytes'] for i,l in zip(IMAGES,st) if l!='D');cost=text_bytes+ib;alloc.append(dict(allocation=st,memory_bytes=cost,image_bytes=ib))
        for q in groups:
            key=q['query_key'];k=st+'_'+key;msg=dict(role='user',content=pre+q['question']+'\nAnswer:');imgs=[image_data[i,l] for i,l in zip(IMAGES,st) if l!='D']
            if imgs:msg['images']=imgs
            body=dict(model=qp['model'],stream=False,think=False,messages=[msg],options=qp['options']);h=sha(canon(body));bodies[k]=body
            l=st[IMAGES.index(q['image_id'])];ss=q['old_no_image_reward'] if l=='D' else q['old_low_reward'] if l=='L' else quality_rows[key+'_512']['reward']
            cells.append(dict(cell=k,allocation=st,query_key=key,request_sha256=h,memory_bytes=cost,surrogate=ss))
            if h in existing:
                r=existing[h];reused[k]=dict(source=r.get('source','pilot'),source_cell=r.get('source_cell',r.get('cell_key')),reward=r['reward'],request_sha256=h,raw_sha256=r['raw_sha256'],packet_id=r['packet_id'],response_id=r['response_id'])
    req(len(cells)==135 and len(reused)==30 and len({r['request_sha256'] for r in cells})==135,'Unexpected reuse/body inventory')
    req(collections.Counter(x['source'] for x in reused.values())=={'pilot':25,'quality':5},'Reuse provenance counts')
    order=sorted(set(bodies)-set(reused),key=lambda k:sha(('BAMO-H8-JOINT-QUALITY-v1|'+k).encode()))
    plan=dict(protocol=P,scope='posthoc h8ep01; full-text visual-only proxy grid; expanded byte budgets; no target transfer; single observations',source_summary_sha256=SOURCE_SUMMARY,source_quality_plan_sha256=sha(canon(qp)),source_audit_sha256=v.AUDIT,source_blind_sha256=v.BLIND,source_runner_sha256=SOURCE_SCRIPT,script_sha256=sha(Path(__file__).read_bytes()),model=qp['model'],digest=qp['digest'],options=qp['options'],encoder=qp['encoder'],groups=groups,allocations=alloc,cells=cells,reused=reused,order=order,prior_judgments=seen,images=[dict(image_id=i,level=l,**m) for (i,l),m in sorted(image_meta.items())])
    return plan,bodies

def batches(plan):return [plan['order'][i:i+35] for i in range(0,len(plan['order']),35)]

def state(out,plan):
    p=out/'state.json';s=load(p) if p.exists() else dict(plan_sha256=sha(canon(plan)),records={});req(s['plan_sha256']==sha(canon(plan)) and set(s['records'])<=set(plan['order']),'State mismatch');return s

def validate_raw(out,plan,s):
    by={r['cell']:r for r in plan['cells']}
    for k,r in s['records'].items():
        req(r['status'] in ('started','failed','answered','context_flagged') and r['request_sha256']==by[k]['request_sha256'],'State contract')
        if r['status'] in ('answered','context_flagged'):
            raw=(out/'raw'/(k+'.json')).read_bytes();req(sha(raw)==r['raw_sha256'],'Raw changed');a=json.loads(raw);req(a['message']['content']==r['answer'] and a['prompt_eval_count']==r['prompt_tokens'] and a['eval_count']==r['generated_tokens'],'Raw/state mismatch')

def packet(plan,s,idx):
    ids=[k for k in batches(plan)[idx-1] if s['records'].get(k,{}).get('status')=='answered'];random.Random(20261202+idx).shuffle(ids);mp={f'R{i:03d}':k for i,k in enumerate(ids,1)};by={x['cell']:x for x in plan['cells']};qby={q['query_key']:q for q in plan['groups']};rows=[dict(response_id=rid,answer=s['records'][k]['answer'],**{f:qby[by[k]['query_key']][f] for f in FIELDS}) for rid,k in mp.items()];p=dict(protocol=P,batch=idx,scoring_rule=v.RULE,answers=rows);p['packet_id']=sha(canon(p));return p,mp

def scores(out,plan,s):
    sc={k:[r['reward']]*2 for k,r in plan['reused'].items()};seen=dict(plan['prior_judgments']);pending=[]
    for idx,ids in enumerate(batches(plan),1):
        d=out/f'batch_{idx:03d}';f=d/'score_decisions.json'
        if not f.exists():pending.append(idx);continue
        req(all(k in s['records'] and s['records'][k]['status']!='started' for k in ids),'Scored unfinished batch')
        p,mp=packet(plan,s,idx);req(p==load(d/'scoring_packet.json') and mp==load(d/'scoring_mapping_private.json'),'Saved packet/mapping changed');iv,ss=check_scores(p,load(f))
        for k,w in ss.items():req(k not in seen or seen[k]==w,'Cross-experiment identical answer judgment conflict');seen[k]=w
        sc.update({mp[r]:w for r,w in iv.items()})
    return sc,pending,seen

def infer_batch(out,plan,bodies,s,idx,ask=v.request):
    v.health(plan,ask);by={r['cell']:r for r in plan['cells']};req(not any(r['status']=='started' for r in s['records'].values()),'Interrupted request: no automatic retry')
    for k in batches(plan)[idx-1]:
        if k in s['records']:continue
        r=dict(status='started',request_sha256=by[k]['request_sha256']);s['records'][k]=r;save(out/'state.json',s);t=time.monotonic()
        try:
            req(sha(canon(bodies[k]))==r['request_sha256'],'Body changed');a=ask('/api/chat',bodies[k],timeout=600);f=out/'raw'/(k+'.json');save(f,a);pt,gt=a['prompt_eval_count'],a['eval_count'];req(type(pt) is int and type(gt) is int and pt>=0 and gt>=0 and a['model']==plan['model'] and a['done'] is True and isinstance(a['message']['content'],str),'Response contract');flag=pt==0 or pt>=7680 or pt+gt>=8192 or gt>=512 or a.get('done_reason')!='stop';r.update(status='context_flagged' if flag else 'answered',raw_sha256=sha(f.read_bytes()),answer=a['message']['content'],prompt_tokens=pt,generated_tokens=gt,seconds=time.monotonic()-t)
        except Exception as e:r.update(status='failed',error=str(e),seconds=time.monotonic()-t);save(out/'state.json',s);print('Paused; failed cell not retried:',k,e,flush=True);return
        save(out/'state.json',s);print(k[:16],r['status'],flush=True)
        if flag:print('Paused after context flag; no retry',flush=True);return
    p,mp=packet(plan,s,idx);d=out/f'batch_{idx:03d}';save(d/'scoring_packet.json',p);save(d/'scoring_mapping_private.json',mp);print('Upload only:',d/'scoring_packet.json')

def analyze(plan,sc):
    qs=plan['groups'];keys=[q['query_key'] for q in qs];cluster=collections.defaultdict(list)
    for q in qs:cluster['roofline' if q['reference_answer'] in ('spires','Obelisks.') else q['query_key']].append(q['query_key'])
    req(len(cluster)==4,'Proposition grouping');by={r['cell']:r for r in plan['cells']};rows=[]
    for a in plan['allocations']:
        st=a['allocation'];ss=[by[st+'_'+k]['surrogate'] for k in keys];iv=[sc.get(st+'_'+k,[0,1]) for k in keys];lo,hi=[sum(x[i] for x in iv)/len(keys) for i in (0,1)];unique=[sum(sum(sc.get(st+'_'+k,[0,1])[i] for k in members)/len(members) for members in cluster.values())/len(cluster) for i in (0,1)]
        rows.append(dict(**a,surrogate_mean=sum(ss)/len(keys),observed_interval=[lo,hi],proposition_balanced_interval=unique,exact_cells=sum(x[0]==x[1] for x in iv),rewards=dict(zip(keys,iv))))
    frontier=[];best=-1
    for r in sorted(rows,key=lambda r:(r['memory_bytes'],-r['surrogate_mean'],r['allocation'])):
        if r['surrogate_mean']>best:frontier.append(dict(allocation=r['allocation'],memory_bytes=r['memory_bytes'],surrogate_mean=r['surrogate_mean']));best=r['surrogate_mean']
    out=dict(rows=rows,surrogate_frontier=frontier,exact_cells=sum(r['exact_cells'] for r in rows),budgets=[])
    if out['exact_cells']==135:
        # Evaluation uses all attainable cost thresholds, with identical budget and text.
        for B in sorted({r['memory_bytes'] for r in rows}):
            feas=[r for r in rows if r['memory_bytes']<=B];binary=[r for r in feas if 'M' not in r['allocation']]
            sel=min(feas,key=lambda r:(-r['surrogate_mean'],r['memory_bytes'],r['allocation']));best=min(feas,key=lambda r:(-r['observed_interval'][0],r['memory_bytes'],r['allocation']));base=min(binary,key=lambda r:(-r['observed_interval'][0],r['memory_bytes'],r['allocation']));actual=sel['observed_interval'][0]
            out['budgets'].append(dict(budget=B,surrogate_arm=sel['allocation'],surrogate_reward=actual,quality_oracle_arm=best['allocation'],quality_oracle=best['observed_interval'][0],binary_oracle_arm=base['allocation'],binary_oracle=base['observed_interval'][0],surrogate_regret=best['observed_interval'][0]-actual,oracle_gain=best['observed_interval'][0]-base['observed_interval'][0]))
        residual=[abs(sc[r['cell']][0]-r['surrogate']) for r in plan['cells']];out['surrogate_mae']=sum(residual)/135;out['nonzero_residual_cells']=sum(x>0 for x in residual)
    return out

def report(out,plan,s):
    sc,pending,_=scores(out,plan,s);a=analyze(plan,sc);save(out/'analysis.json',a);r=dict(protocol=P,scope=plan['scope'],plan_sha256=sha(canon(plan)),allocations=27,logical_cells=135,reused_cells=30,new_calls_planned=105,attempted=len(s['records']),new_status=dict(collections.Counter(x['status'] for x in s['records'].values())),exact_cells=a['exact_cells'],pending_batches=pending,surrogate_frontier=a['surrogate_frontier'],surrogate_mae=a.get('surrogate_mae'),nonzero_residual_cells=a.get('nonzero_residual_cells'),budgets=a['budgets'],context_certified=False);save(out/'summary.json',r);print(json.dumps(r,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['plan','check','infer','ingest','status','self-test']);p.add_argument('--audit',type=Path,default=Path.home()/'Downloads/bamo_h8_reward_pilot_audit_v1.zip');p.add_argument('--blind',type=Path,default=Path.home()/'Downloads/bamo_h8_blind_semantic_review_v1.zip');p.add_argument('--quality',type=Path,default=Path('results/memgallery/h8_visual_quality_v1'));p.add_argument('--output',type=Path,default=Path('results/memgallery/h8_joint_quality_v1'));p.add_argument('--decisions',type=Path);p.add_argument('--test-packet',type=Path);p.add_argument('--test-decisions',type=Path);p.add_argument('--test-summary',type=Path);a=p.parse_args()
    test=a.action=='self-test' and a.test_packet is not None;plan,bodies=build(a.audit,a.blind,a.quality,packet_path=a.test_packet,decisions_path=a.test_decisions,summary_path=a.test_summary,test=test)
    if a.action=='self-test':
        calls=[]
        def mock(ep,body=None,timeout=600):
            if ep=='/api/tags':return {'models':[dict(name=plan['model'],digest=plan['digest'])]}
            calls.append(sha(canon(body)));return dict(model=plan['model'],done=True,done_reason='stop',message={'content':'Synthetic test response '+str(len(calls))},prompt_eval_count=100,eval_count=5)
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);s=state(out,plan)
            for idx in (1,2,3):
                infer_batch(out,plan,bodies,s,idx,mock);validate_raw(out,plan,s);d=out/f'batch_{idx:03d}';pk,mp=packet(plan,s,idx);req(len(mp)==35,'Mock batch inventory');dec=dict(protocol=P,packet_id=pk['packet_id'],reviewer='mock',rows=[dict(response_id=k,judgments=dict(criterion_1='no',criterion_2='no'),notes='Synthetic test') for k in mp]);save(d/'score_decisions.json',dec);scores(out,plan,s)
            sc,pend,_=scores(out,plan,s);r=analyze(plan,sc);req(len(calls)==len(set(calls))==105 and len(sc)==135 and not pend and r['exact_cells']==135 and len(r['budgets'])>0,'Mock full matrix');req(all(x['surrogate_regret']>=-1e-12 and x['oracle_gain']>=-1e-12 for x in r['budgets']),'Oracle bound');req(r['surrogate_frontier'][-1]['memory_bytes']==90498 and r['surrogate_frontier'][-1]['surrogate_mean']==.8,'Surrogate frontier')
        print('H8 joint quality self-test passed: real source archives, 30 exact request reuses, 105 mock calls, 135 rewards, 27-state frontier. No real inference.');return
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);pf=out/'plan_private.json'
        if a.action=='plan':req(not pf.exists() or load(pf)==plan,'Existing plan changed');save(pf,plan);report(out,plan,state(out,plan));return
        req(pf.exists() and load(pf)==plan,'Run plan first or locked plan changed');s=state(out,plan);validate_raw(out,plan,s)
        if a.action=='check':v.health(plan);print('Model digest verified; no chat calls.');return
        _,pend,seen=scores(out,plan,s)
        if a.action=='infer':
            req(pend,'All batches scored');idx=pend[0];d=out/f'batch_{idx:03d}';req(not (d/'scoring_packet.json').exists(),'Score the exported batch before continuing');infer_batch(out,plan,bodies,s,idx);s=state(out,plan);validate_raw(out,plan,s)
        if a.action=='ingest':
            req(pend and a.decisions,'Provide pending batch decisions');idx=pend[0];d=out/f'batch_{idx:03d}';pk,mp=packet(plan,s,idx);req(pk==load(d/'scoring_packet.json') and mp==load(d/'scoring_mapping_private.json'),'Packet mismatch');dec=load(a.decisions);_,ss=check_scores(pk,dec)
            for k,w in ss.items():req(k not in seen or seen[k]==w,'Cross-experiment score conflict')
            save(d/'score_decisions.json',dec)
        report(out,plan,s)
if __name__=='__main__':main()
