#!/usr/bin/env python3
"""Locked H7 oracle collection, independent of acquisition policy. Local Ollama only."""
import argparse, base64, fcntl, hashlib, json, os, random, re, tempfile, time
import urllib.request
from pathlib import Path
from contextlib import contextmanager

PROTOCOL='bamo-h7-reward-collection-v1'
POOL='bamo-h7-allocation-pools-v1'
ROOT=Path('results/memgallery/history_allocation_pools_v1')
OUT=Path('results/memgallery/history_reward_collection_v1')
LOCKS=['0b4d75fc07f9b98c4ee5444c3b473b7eb824147da6f2bbc25b8061e49625fd21','598c30b872231bb8c6798f20eba53b3fe4ad6391fb1727be10050e80a9723423','3cb8fe757b72f391d2e148cfbe79198a0a21db93dd297e25847ee01574fc33c2','38a9d16226538862b4af52a69efb559416a4a1e9a9e0ad6b1d03829bf5706d82','c0b410dacfe78644b1430f6c9a6f125479c8f46f5b4694644e20dc0d4a935c1b','14a738bc3504c166d42d9202ef2a88262bb2f51de7945b555af0e5de02b7b2e4']
DIMS=[(14,12),(24,6),(14,10),(14,7),(14,10),(14,5)]
MODEL='qwen3.5:27b'; DIGEST='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
OPTIONS=dict(num_ctx=8192,num_predict=512,seed=2026,temperature=0)
URL='http://127.0.0.1:11434'
RULE='Judge answer content only using the fixed rubric and reference. Each criterion: yes, no, or uncertain. Credit semantic paraphrases; missing content is no; genuinely ambiguous judgments are uncertain. Do not infer the allocation or reward evidence availability. Nested atomic precision implies core identification. Each criterion contributes 0.5.'

def check(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def canon(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def load(p): return json.loads(p.read_bytes())
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=p.parent,delete=False) as f:
        name=f.name; json.dump(x,f,ensure_ascii=False,indent=2,sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(name,p)
def request(endpoint,body=None,timeout=600):
    q=urllib.request.Request(URL+endpoint,data=None if body is None else canon(body),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(q,timeout=timeout) as r: return json.load(r)
def interval(j):
    check(set(j)=={'criterion_1','criterion_2'} and set(j.values())<={'yes','no','uncertain'},'Invalid rubric judgments')
    lo=sum(v=='yes' for v in j.values())/2
    return [lo,lo+sum(v=='uncertain' for v in j.values())/2]

class Pool:
    def __init__(self,root):
        self.cells={}; self.probes={}; self.arms={}; self.blobs={}; self.prompts={}; self.pilot=[]
        s=load(root/'summary.json'); check(s['protocol']==POOL and s['status']=='allocation_pools_locked' and s['total_cells']==760,'Wrong summary')
        check(s['cohort_sha256']=='7f36e4f3ff0f618a96709b87139a397c679e015533d787ce22c817b1e8e1e5bd','Wrong cohort')
        check(s['locked_probes_sha256']=='e68622f786e7d7b4c0c5067707a1d0f9dc9b5c00113baff6d0a530fbd81b31f9','Wrong probes lock')
        self.configs={}
        for i,(na,nq) in enumerate(DIMS,1):
            ep=f'ep{i:02d}'; d=root/ep; cb=(d/'config.json').read_bytes(); c=json.loads(cb)
            check(sha(cb)==LOCKS[i-1] and s['episodes'][i-1]['config_sha256']==LOCKS[i-1],ep+' config changed')
            check(c['protocol']==POOL and c['episode_alias']==ep and c['model']==MODEL and c['model_digest']==DIGEST and c['options']==OPTIONS and c['think'] is False and c['answer_endpoint']=='/api/chat','Invalid request contract')
            self.configs[ep]=sha(cb)
            for name,h in c['files'].items():
                b=(d/name).read_bytes(); check(sha(b)==h,ep+' changed file '+name)
            aa=load(d/'allocations.json'); qq=load(d/'probes.json'); cc=load(d/'cells.json')
            check(len(aa)==na and len(qq)==nq and len(cc)==na*nq,'Wrong matrix dimensions')
            a={x['arm_id']:x for x in aa}; q={x['probe_id']:x for x in qq}
            check(list(a)==[f'A{j:02d}' for j in range(na)] and list(q)==[f'Q{j:02d}' for j in range(1,nq+1)],'Arm/probe order mismatch')
            for h,m in c['images'].items():
                b=(d/'images'/f'{h}.jpg').read_bytes(); check(sha(b)==h and len(b)==m['bytes'],'Image mismatch'); self.blobs[h]=base64.b64encode(b).decode()
            for x in aa:
                check(x['memory_bytes']==x['user_bytes']+x['answer_bytes']+x['image_bytes'] and x['image_bytes']==sum(c['images'][h]['bytes'] for h in x['image_hashes']),'Invalid cost')
            for p in qq: check(set(p['rubric'])=={'criterion_1','criterion_2'},'Rubric changed')
            for x in cc:
                cid=x['cell_id']; aid=x['arm_id']; qid=x['probe_id']; key=ep+'/'+cid; arm=a[aid]
                check(cid==aid+'_'+qid and key not in self.cells and qid in q,'Cell identity mismatch')
                check(all(x[k]==arm[k] for k in ('allocation','image_hashes','memory_bytes')),'Cell/arm mismatch')
                b=(d/'prompts'/f'{cid}.txt').read_bytes(); check(sha(b)==x['prompt_sha256'] and len(b)==x['prompt_bytes'],'Prompt mismatch')
                self.cells[key]=x; self.prompts[key]=b.decode(); self.probes[key]=q[qid]
            check(all(ep+'/'+ai+'_'+qi in self.cells for ai in a for qi in q),'Incomplete Cartesian matrix')
            self.arms[ep]=aa
            zero=next(x for x in aa if x['allocation']=='000:'+'D'*len(aa[0]['allocation'].split(':')[1]))
            text=next(x for x in aa if x['allocation']=='111:'+'D'*len(aa[0]['allocation'].split(':')[1]))
            full=max(aa,key=lambda x:x['memory_bytes'])
            # Same first probe for empty/full text; max prompt for full multimodal.
            q0=qq[0]['probe_id']; full_keys=[ep+'/'+full['arm_id']+'_'+qi for qi in q]
            self.pilot += [ep+'/'+zero['arm_id']+'_'+q0,ep+'/'+text['arm_id']+'_'+q0,max(full_keys,key=lambda k:(self.cells[k]['prompt_bytes'],k))]
        check(len(self.cells)==760 and len(set(self.pilot))==18,'Unexpected plan size')
        self.order=self.pilot+sorted(set(self.cells)-set(self.pilot),key=lambda k:(sha(('BAMO-H7-ORACLE-v1|'+k).encode()),k))
        self.lock=dict(protocol=PROTOCOL,configs=self.configs,model=MODEL,digest=DIGEST,options=OPTIONS,order_sha256=sha(canon(self.order)),script_sha256=sha(Path(__file__).read_bytes()),pilot=self.pilot)
    def body(self,k):
        msg=dict(role='user',content=self.prompts[k]); hs=self.cells[k]['image_hashes']
        if hs: msg['images']=[self.blobs[h] for h in hs]
        return dict(model=MODEL,stream=False,think=False,messages=[msg],options=OPTIONS)

@contextmanager
def locked(out):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); yield

def state(pool,out):
    p=out/'state.json'
    if not p.exists(): return dict(lock=pool.lock,cells={},batches=[])
    s=load(p); check(s['lock']==pool.lock,'Run lock changed')
    ids=[k for b in s['batches'] for k in b['selected']]
    check(ids==pool.order[:len(ids)] and set(ids)==set(s['cells']),'Run selection changed')
    check([b['number'] for b in s['batches']]==list(range(1,len(s['batches'])+1)),'Batch numbering changed')
    for b in s['batches']:
        for k in b['selected']:
            r=s['cells'][k]; check(r['batch']==b['number'],'Batch metadata changed')
            if r['status']!='queued': check(r['request_sha256']==sha(canon(pool.body(k))),'Request hash mismatch')
            if r['status'] in ('answered','scored'):
                raw=out/f"batch_{b['number']:03d}"/'raw'/(k.replace('/','__')+'.json')
                check(sha(raw.read_bytes())==r['raw_sha256'],'Raw response changed')
                z=load(raw); check(z['message']['content']==r['answer'] and z['done'] is True and z['done_reason']=='stop','Answer mismatch')
                check(all(z.get(f)==r[g] for f,g in [('prompt_eval_count','prompt_tokens'),('eval_count','generated_tokens')]),'Token mismatch')
                if r['status']=='scored': check(interval(r['judgments'])==r['interval'],'Score interval mismatch')
        if b['status']=='closed' and 'packet_id' in b:
            bd=out/f"batch_{b['number']:03d}"; p,mp=packet(pool,s,b); d=load(bd/'score_decisions.json')
            check(p==load(bd/'scoring_packet.json') and mp==load(bd/'scoring_mapping_private.json') and p['packet_id']==b['packet_id']==d['packet_id'] and sha(canon(d))==b['score_sha256'],'Closed scoring packet changed')
            for row in d['rows']:
                r=s['cells'][mp[row['response_id']]]; check(r['status']=='scored' and r['judgments']==row['judgments'] and r['notes']==row['notes'],'Score changed')
    return s

def pending(s): return next((b for b in s['batches'] if b['status']!='closed'),None)
def packet(pool,s,b):
    ids=[k for k in b['selected'] if s['cells'][k]['status'] in ('answered','scored')]; random.Random(8126+b['number']).shuffle(ids)
    mp={f'R{i:03d}':k for i,k in enumerate(ids,1)}
    rows=[dict(response_id=rid,question=pool.probes[k]['question'],reference_answer=pool.probes[k]['reference_answer'],rubric=pool.probes[k]['rubric'],rubric_type=pool.probes[k]['rubric_type'],answer=s['cells'][k]['answer']) for rid,k in mp.items()]
    p=dict(protocol=PROTOCOL,batch=b['number'],scoring_rule=RULE,answers=rows); p['packet_id']=sha(canon(p)); return p,mp

def publish(pool,s,b,out):
    p,mp=packet(pool,s,b); bd=out/f"batch_{b['number']:03d}"
    if not mp: b['status']='closed'; return
    save(bd/'scoring_packet.json',p); save(bd/'scoring_mapping_private.json',mp)
    save(bd/'score_decisions_template.json',dict(protocol=PROTOCOL,packet_id=p['packet_id'],reviewer='',rows=[dict(response_id=r['response_id'],judgments={k:'' for k in r['rubric']},notes='') for r in p['answers']]))
    b.update(status='awaiting_scores',packet_id=p['packet_id']); print('Upload only:',bd/'scoring_packet.json',flush=True)

def infer(pool,s,out,cap,batch,timeout,allow_failure=False,requester=request):
    b=pending(s)
    if b and b['status']=='awaiting_scores': print('Score pending batch first.'); publish(pool,s,b,out); return
    check(18<=cap<=760 and 1<=batch<=100,'Invalid cap or batch size')
    check(len(s['cells'])<=cap,'Cap below existing reservations')
    if len(s['cells'])>=18 and not b:
        check(all(s['cells'][k]['status'] in ('scored','failed') for k in pool.pilot),'Pilot not finalized')
        check(allow_failure or all(s['cells'][k]['status']=='scored' for k in pool.pilot),'Pilot has failed requests; diagnose before explicit --allow-pilot-failure')
    if not b and len(s['cells'])==cap: print('Cap reached.'); return
    models=requester('/api/tags',timeout=30)['models']; matches=[m for m in models if MODEL in (m.get('name'),m.get('model'))]
    check(len(matches)==1 and matches[0].get('digest')==DIGEST,'Installed model digest mismatch')
    if b:
        for k in b['selected']:
            r=s['cells'][k]
            if r['status']=='started': r.update(status='failed',error='Interrupted request: charged, no retry; actual cost unknown')
    else:
        n=len(s['cells']); end=min(cap,n+batch,18 if n<18 else 760)
        sel=pool.order[n:end]; b=dict(number=len(s['batches'])+1,status='running',selected=sel); s['batches'].append(b)
        for k in sel: s['cells'][k]=dict(status='queued',batch=b['number'])
    save(out/'state.json',s); bd=out/f"batch_{b['number']:03d}"
    for k in b['selected']:
        r=s['cells'][k]
        if r['status']!='queued': continue
        body=pool.body(k); r.update(status='started',request_sha256=sha(canon(body))); save(out/'state.json',s); t=time.monotonic()
        try:
            z=requester('/api/chat',body,timeout=timeout); path=bd/'raw'/(k.replace('/','__')+'.json'); save(path,z)
            r.update(raw_sha256=sha(path.read_bytes()),prompt_tokens=z.get('prompt_eval_count'),generated_tokens=z.get('eval_count'),done_reason=z.get('done_reason'))
            check(z.get('done') is True and z.get('done_reason')=='stop','Incomplete generation')
            ans=z['message']['content']; check(isinstance(ans,str) and ans.strip(),'Empty answer')
            check(all(type(r[f]) is int and r[f]>=0 for f in ('prompt_tokens','generated_tokens')),'Missing token counts')
            r.update(status='answered',answer=ans)
        except Exception as e: r.update(status='failed',error=str(e))
        r['seconds']=round(time.monotonic()-t,3); save(out/'state.json',s); print(k,r['status'],r['seconds'],r.get('error',''),flush=True)
    publish(pool,s,b,out); save(out/'state.json',s)

def ingest(pool,s,out,decision):
    b=pending(s); check(b and b['status']=='awaiting_scores','No batch awaiting scores')
    p,mp=packet(pool,s,b); bd=out/f"batch_{b['number']:03d}"; d=load(decision)
    check(p==load(bd/'scoring_packet.json') and mp==load(bd/'scoring_mapping_private.json') and p['packet_id']==b['packet_id'],'Packet changed')
    check(d['protocol']==PROTOCOL and d['packet_id']==p['packet_id'] and isinstance(d['reviewer'],str) and d['reviewer'].strip(),'Wrong score file')
    rows=d['rows']; check(len(rows)==len(mp) and {r['response_id'] for r in rows}==set(mp),'Wrong response inventory')
    updates={}
    for row in rows:
        j=row['judgments']; check(isinstance(row['notes'],str) and row['notes'].strip(),'Missing notes')
        k=mp[row['response_id']]; updates[k]=dict(status='scored',interval=interval(j),judgments=j,notes=row['notes'],reviewer=d['reviewer'],packet_id=p['packet_id'])
        if pool.probes[k].get('rubric_type')=='atomic': check(not (j['criterion_1']=='no' and j['criterion_2']=='yes'),'Atomic precision cannot be yes when core identification is no')
    for k,r in updates.items(): s['cells'][k].update(r)
    save(bd/'score_decisions.json',d); b.update(status='closed',score_sha256=sha(canon(d))); save(out/'state.json',s)

def report(pool,s,out):
    by={}; rows=[]
    for k in pool.order:
        r=s['cells'].get(k,{}); ep,cid=k.split('/'); status=r.get('status','unattempted'); lo,hi=r.get('interval',[0.,1.]); row=dict(episode=ep,cell_id=cid,status=status,lower=lo,upper=hi,prompt_tokens=r.get('prompt_tokens'),generated_tokens=r.get('generated_tokens'),seconds=r.get('seconds')); rows.append(row)
    for ep in pool.configs:
        rr=[r for r in rows if r['episode']==ep]; by[ep]=dict(cells=len(rr),attempted=sum(r['status'] not in ('queued','unattempted') for r in rr),exact=sum(r['lower']==r['upper'] for r in rr),failed=sum(r['status']=='failed' for r in rr),answered_unscored=sum(r['status']=='answered' for r in rr),partial=sum(0<r['upper']-r['lower']<1 for r in rr))
    counts={k:sum(r['status']==k for r in rows) for k in ('unattempted','queued','started','failed','answered','scored')}
    att=[r for r in rows if r['status'] not in ('unattempted','queued')]
    cost={k:dict(known_sum=sum(r[k] for r in att if r[k] is not None),missing=sum(r[k] is None for r in att)) for k in ('prompt_tokens','generated_tokens','seconds')}
    summary=dict(protocol=PROTOCOL,scope='fixed oracle collection; no policy efficiency measured; exactness conditional on reviewer',counts=counts,attempted=len(att),exact=sum(r['lower']==r['upper'] for r in rows),total_cells=760,by_episode=by,cost=cost,pending_batch=pending(s),config_hashes=pool.configs,order_sha256=pool.lock['order_sha256'])
    save(out/'summary.json',summary); save(out/'reward_intervals.json',rows); print(json.dumps(summary,indent=2),flush=True)

def selftest(pool):
    assert interval(dict(criterion_1='yes',criterion_2='uncertain'))==[.5,1.]
    assert interval(dict(criterion_1='no',criterion_2='uncertain'))==[0.,.5]
    assert interval(dict(criterion_1='yes',criterion_2='no'))==[.5,.5]
    calls=[]
    def mock(endpoint,body=None,timeout=600):
        if endpoint=='/api/tags': return {'models':[dict(name=MODEL,digest=DIGEST)]}
        calls.append(body); return dict(done=True,done_reason='stop',message={'content':'Mock response only.'},prompt_eval_count=123,eval_count=4)
    with tempfile.TemporaryDirectory() as td:
        out=Path(td); s=state(pool,out); infer(pool,s,out,18,18,1,requester=mock); assert len(calls)==18
        s=state(pool,out); infer(pool,s,out,18,18,1,requester=mock); assert len(calls)==18
        b=pending(s); p,mp=packet(pool,s,b); assert all('cell_id' not in x and 'allocation' not in x for x in p['answers'])
        d=dict(protocol=PROTOCOL,packet_id=p['packet_id'],reviewer='mock',rows=[dict(response_id=k,judgments=dict(criterion_1='no',criterion_2='no'),notes='Mock only') for k in mp]); save(out/'mock.json',d)
        ingest(pool,s,out,out/'mock.json'); s=state(pool,out); assert not pending(s) and len(calls)==18 and all(r['interval']==[0,0] for r in s['cells'].values())
        infer(pool,s,out,18,18,1,requester=mock); assert len(calls)==18
        infer(pool,s,out,19,1,1,requester=mock); assert len(calls)==19
        s=state(pool,out); report(pool,s,out)
    with tempfile.TemporaryDirectory() as td:
        out=Path(td); s=state(pool,out); k=pool.order[0]
        s['batches']=[dict(number=1,status='running',selected=[k])]
        s['cells'][k]=dict(status='started',batch=1,request_sha256=sha(canon(pool.body(k))))
        save(out/'state.json',s); n=len(calls)
        infer(pool,state(pool,out),out,18,18,1,requester=mock)
        s=state(pool,out); assert len(calls)==n and s['cells'][k]['status']=='failed' and not pending(s)
        report(pool,s,out); assert load(out/'summary.json')['cost']['seconds']['missing']==1
    print('H7 acquisition self-test passed: real locked pool, 19 mock requests, blinded packet, score import, resume, call cap and interrupted-request handling; no real inference.')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['plan','infer','ingest','status','self-test']); p.add_argument('--pool',type=Path,default=ROOT); p.add_argument('--output',type=Path,default=OUT); p.add_argument('--max-calls',type=int,default=18); p.add_argument('--batch-size',type=int,default=18); p.add_argument('--timeout',type=int,default=600); p.add_argument('--decisions',type=Path); p.add_argument('--allow-pilot-failure',action='store_true'); a=p.parse_args(); pool=Pool(a.pool)
    if a.action=='plan':
        for k in pool.pilot: print(k,pool.cells[k]['allocation'],'images=',len(pool.cells[k]['image_hashes']),'prompt_bytes=',pool.cells[k]['prompt_bytes'])
        print('18 pilot cells; full matrix 760; order SHA256',pool.lock['order_sha256'],'; no calls'); return
    if a.action=='self-test': selftest(pool); return
    with locked(a.output):
        s=state(pool,a.output)
        if a.action=='infer': infer(pool,s,a.output,a.max_calls,a.batch_size,a.timeout,a.allow_pilot_failure)
        elif a.action=='ingest': check(a.decisions is not None,'--decisions required'); ingest(pool,s,a.output,a.decisions)
        report(pool,s,a.output)
if __name__=='__main__': main()
