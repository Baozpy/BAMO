#!/usr/bin/env python3
"""H5b: real, batched online reward acquisition on the locked history-only pool.
No benchmark QA/reward access. Manual/model-assisted scoring is external.
Each attempted answer call is charged; uncertain judgments retain intervals.
"""
import argparse
import base64
import csv
import fcntl
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import generate_history_probes_v2 as gen

PROTOCOL='bamo-history-online-acquisition-v1'
POOL_PROTOCOL='bamo-history-probe-pool-dev-v1'
RHO=.5
EPS=1e-10
RULE='Judge answer content using only the supplied fixed rubric and reference. Each criterion is yes/no/uncertain; credit paraphrases. Missing required content is no, ambiguity is uncertain. Do not infer or reward the allocation condition. Each of two criteria contributes 0.5.'

def check(x,msg):
    if not x: raise ValueError(msg)

def sha(b): return hashlib.sha256(b).hexdigest()
def canon(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def load(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=p.parent,delete=False) as f:
        name=f.name; json.dump(x,f,ensure_ascii=False,indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(name,p)

class Pool:
    def __init__(self,root):
        self.root=root; self.cfg=load(root/'config.json'); c=self.cfg
        check(c['protocol']==POOL_PROTOCOL and c['arm_count']==20 and c['cell_count']==100,'Wrong pool contract')
        check(c['answer_endpoint']=='/api/chat' and c['think'] is False and c['options']==dict(temperature=0,seed=2026,num_ctx=8192,num_predict=512),'Unexpected inference config')
        check(set(c['manifest_hashes'])=={'probes.json','allocations.json','cells.json'},'Wrong manifest inventory')
        for fn,h in c['manifest_hashes'].items(): check(sha((root/fn).read_bytes())==h,'Changed pool manifest '+fn)
        self.arms=load(root/'allocations.json'); self.probes=load(root/'probes.json'); cells=load(root/'cells.json')
        check(len(self.arms)==20 and len(self.probes)==5 and len(cells)==100,'Wrong dimensions')
        check([a['arm_id'] for a in self.arms]==[f'A{i:02d}' for i in range(20)],'Unexpected arm order')
        check([p['probe_id'] for p in self.probes]==[f'Q{i:02d}' for i in range(1,6)],'Unexpected probe order')
        check(all(len(p['rubric'])==2 for p in self.probes),'Expected two criteria')
        self.cells={x['cell_id']:x for x in cells}; self.q={p['probe_id']:p for p in self.probes}; self.a={a['arm_id']:a for a in self.arms}
        check(len(self.cells)==100,'Duplicate cell IDs')
        self.cost=np.array([a['memory_bytes'] for a in self.arms],dtype=int)
        check(self.cost[0]==0 and np.all(np.diff(self.cost)>=0) and self.cost[-1]>0,'Invalid byte costs')
        self.domain=domain(self.cost)
        self.blobs={}; self.prompts={}
        for h,meta in c['images'].items():
            check(re.fullmatch('[0-9a-f]{64}',h),'Invalid asset hash')
            b=(root/'images'/f'{h}.jpg').read_bytes(); check(len(b)==meta['bytes'] and sha(b)==h,'Changed JPEG '+h)
            self.blobs[h]=base64.b64encode(b).decode()
        for i,a in enumerate(self.arms):
            check(a['memory_bytes']==a['user_bytes']+a['answer_bytes']+a['image_bytes'],'Invalid cost')
            check(sum(c['images'][h]['bytes'] for h in a['image_hashes'])==a['image_bytes'],'Invalid image cost')
            for p in self.probes:
                cid=a['arm_id']+'_'+p['probe_id']; x=self.cells[cid]
                check(x['arm_id']==a['arm_id'] and x['probe_id']==p['probe_id'] and x['allocation']==a['allocation'] and x['memory_bytes']==a['memory_bytes'] and x['image_hashes']==a['image_hashes'],'Cell metadata differs: '+cid)
                b=(root/'prompts'/f'{cid}.txt').read_bytes(); check(sha(b)==x['prompt_sha256'],'Changed prompt '+cid)
                self.prompts[cid]=b.decode('utf-8')
        self.hash=sha((root/'config.json').read_bytes())
    def cid(self,i,j): return self.arms[i]['arm_id']+'_'+self.probes[j]['probe_id']
    def body(self,cid):
        x=self.cells[cid]; m=dict(role='user',content=self.prompts[cid]); hs=x['image_hashes']
        if hs: m['images']=[self.blobs[h] for h in hs]
        return dict(model=self.cfg['model'],stream=False,think=False,messages=[m],options=self.cfg['options'])

def domain(cost):
    b=sorted(set(map(int,cost))); out=[]
    for k,x in enumerate(b):
        f=np.flatnonzero(cost<=x); w=(b[k+1]-x)/b[-1] if k+1<len(b) else 0.
        # New pool has no lexical-baseline metadata: tie preference is cheapest arm.
        out.append((x,f,w,int(f[0])))
    check(abs(sum(x[2] for x in out)-1)<EPS,'Budget weights invalid'); return out

def bounds(pool,s):
    L=np.zeros((20,5)); H=np.ones((20,5)); attempted=np.zeros((20,5),bool)
    for i in range(20):
        for j in range(5):
            r=s['cells'].get(pool.cid(i,j))
            if r is not None:
                attempted[i,j]=True
                if r['status']=='scored': L[i,j],H[i,j]=r['interval']
    return L,H,attempted

def score_interval(j):
    check(len(j)==2 and set(j.values())<={'yes','no','uncertain'},'Invalid judgments')
    lo=sum(v=='yes' for v in j.values())/2; hi=lo+sum(v=='uncertain' for v in j.values())/2
    return [lo,hi]

def choose_batch(core,L,H,dom,unavailable,k):
    states,upper,lower,ud,ld=core.state(L,H,dom,RHO)
    score=np.zeros_like(L)
    for _,f,w,_,a,U,V,_,l in states:
        if len(f)<2 or U-V<=core.EPS or w<=0: continue
        core.witness_row(score,upper,ud,a,f,RHO,w)
        opt=f[l<=V+core.EPS]
        for i in opt: core.witness_row(score,lower,ld,int(i),f,RHO,w/len(opt))
    score*=H-L
    unavailable=unavailable.copy(); selected=[]
    for _ in range(k):
        mask=(H>L+core.EPS)&~unavailable
        if not mask.any(): break
        mx=score[mask].max()
        if mx<=core.EPS:
            ij=min(map(tuple,np.argwhere(mask)),key=lambda z:(int((~mask)[z[0]].sum()),int((~mask)[:,z[1]].sum()),z))
        else: ij=tuple(np.argwhere(mask&(score>=mx-core.EPS))[0])
        selected.append(tuple(map(int,ij))); unavailable[ij]=True
    return selected

def report(pool,s,core,out=None):
    L,H,_=bounds(pool,s); states=core.state(L,H,pool.domain,RHO)[0]
    rows=[]
    for b,f,w,base,a,U,V,_,_ in states:
        check(U+EPS>=V,'Inverted certificate')
        rows.append(dict(budget_bytes=int(b),weight=float(w),selected_arm=pool.arms[a]['arm_id'],allocation=pool.arms[a]['allocation'],upper=float(U),lower=float(V),gap=max(0.,float(U-V))))
    gaps=sum(r['weight']*r['gap'] for r in rows)
    attempts=sum(r['status']!='queued' for r in s['cells'].values())
    counts={k:sum(r['status']==k for r in s['cells'].values()) for k in ('queued','started','failed','answered','scored')}
    result=dict(protocol=PROTOCOL,attempted_calls=attempts,exact_cells=int(np.sum(H-L<=EPS)),partial_cells=int(np.sum((H-L>EPS)&(H-L<1-EPS))),status_counts=counts,weighted_gap=gaps,max_pointwise_gap=max(r['gap'] for r in rows),weighted_upper=sum(r['weight']*r['upper'] for r in rows),answer_seconds=sum(r.get('seconds',0) for r in s['cells'].values()),scope='single fixed development pool; bounds conditional on scoring correctness; no target transfer guarantee',budget_states=rows)
    if out:
        save(out/'summary.json',result)
        with (out/'budget_states.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps({k:v for k,v in result.items() if k!='budget_states'},indent=2),flush=True)
    return result

def new_state(pool,core):
    return dict(protocol=PROTOCOL,pool_config_sha256=pool.hash,core_sha256=sha(Path(core.__file__).read_bytes()),script_sha256=sha(Path(__file__).read_bytes()),rho=RHO,tie_policy='cheapest_feasible_then_core_order',policy='batched_shared_budget_witness',cells={},batches=[])

def get_state(pool,core,out):
    expected=new_state(pool,core)
    if not (out/'state.json').exists(): return expected
    s=load(out/'state.json')
    for k,v in expected.items():
        if k not in ('cells','batches'): check(s[k]==v,'Run provenance changed: '+k)
    check(set(s['cells'])<=set(pool.cells),'Invalid state cells'); return s

@contextmanager
def locked(out):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def packet(pool,s,b):
    ids=[c for c in b['selected'] if s['cells'][c]['status'] in ('answered','scored')]
    random.Random(8126+b['number']).shuffle(ids)
    mp={f'R{i:03d}':c for i,c in enumerate(ids,1)}; rows=[]
    for rid,cid in mp.items():
        q=pool.q[pool.cells[cid]['probe_id']]; r=s['cells'][cid]
        rows.append(dict(response_id=rid,probe_id=q['probe_id'],question=q['question'],reference_answer=q['reference_answer'],original_scoring_key=q['scoring_key'],rubric=q['rubric'],answer=r['answer']))
    p=dict(protocol=PROTOCOL,batch=b['number'],scoring_rule=RULE,answers=rows); p['packet_id']=sha(canon(p))
    return p,mp

def publish(pool,s,b,out):
    p,mp=packet(pool,s,b); bd=out/f"batch_{b['number']:03d}"
    if not mp: b['status']='closed'; return
    save(bd/'scoring_packet.json',p); save(bd/'scoring_mapping_private.json',mp)
    save(bd/'score_decisions_template.json',dict(protocol=PROTOCOL,packet_id=p['packet_id'],reviewer='',rows=[dict(response_id=r['response_id'],judgments={k:'' for k in r['rubric']},notes='') for r in p['answers']]))
    b['status']='awaiting_scores'; b['packet_id']=p['packet_id']
    print('Upload only:',bd/'scoring_packet.json',flush=True)

def pending(s): return next((b for b in s['batches'] if b['status']!='closed'),None)

def infer(a,pool,core,out,s,requester=gen.request):
    b=pending(s)
    if b and b['status']=='awaiting_scores':
        publish(pool,s,b,out); save(out/'state.json',s); print('Score pending batch before further inference.'); return
    # Do not re-call an interrupted request: conservatively charge it as attempted.
    if b:
        for cid in b['selected']:
            r=s['cells'][cid]
            if r['status']=='started': r.update(status='failed',error='Interrupted request; charged, not automatically retried')
        save(out/'state.json',s)
    else:
        used=len(s['cells']); k=min(a.batch_size,a.max_calls-used)
        if k<=0: print('Call cap reached; no inference.'); return
        L,H,mask=bounds(pool,s); sel=[pool.cid(i,j) for i,j in choose_batch(core,L,H,pool.domain,mask,k)]
        if not sel: print('No eligible cells remain.'); return
        print('Selected:',', '.join(sel),flush=True)
        b=dict(number=len(s['batches'])+1,selected=sel,status='running'); s['batches'].append(b)
        for cid in sel: s['cells'][cid]=dict(status='queued',batch=b['number'])
        save(out/'state.json',s)
    u=urllib.parse.urlparse(a.url); check(u.scheme=='http' and u.hostname in ('localhost','127.0.0.1','::1') and not u.username and not u.password and not u.query and not u.fragment and u.path in ('','/'),'Only local Ollama HTTP allowed')
    models=requester(a.url,'/api/tags',timeout=30)['models']; matches=[m for m in models if pool.cfg['model'] in (m.get('name'),m.get('model'))]
    check(len(matches)==1 and matches[0].get('digest')==pool.cfg['model_digest'],'Installed model digest changed')
    check(len(s['cells'])<=a.max_calls,'Existing reservation exceeds supplied call cap')
    bd=out/f"batch_{b['number']:03d}"
    for cid in b['selected']:
        r=s['cells'][cid]
        if r['status']!='queued': continue
        body=pool.body(cid); r.update(status='started',request_sha256=sha(canon(body))); save(out/'state.json',s); t=time.monotonic()
        try:
            res=requester(a.url,'/api/chat',body,timeout=a.timeout); save(bd/'raw'/f'{cid}.json',res)
            r.update(prompt_tokens=res.get('prompt_eval_count'),generated_tokens=res.get('eval_count'),done_reason=res.get('done_reason'))
            check(res.get('done') is True and res.get('done_reason')=='stop','Incomplete answer')
            ans=res['message']['content']; check(isinstance(ans,str) and ans.strip(),'Empty answer'); r.update(status='answered',answer=ans)
        except Exception as e: r.update(status='failed',error=str(e))
        r['seconds']=round(time.monotonic()-t,3); save(out/'state.json',s); print(cid,r['status'],r['seconds'],r.get('error',''),flush=True)
    publish(pool,s,b,out); save(out/'state.json',s)

def ingest(pool,s,core,out,decisions):
    b=pending(s); check(b and b['status']=='awaiting_scores','No batch awaiting scores')
    p,mp=packet(pool,s,b); bd=out/f"batch_{b['number']:03d}"
    check(p==load(bd/'scoring_packet.json') and mp==load(bd/'scoring_mapping_private.json') and p['packet_id']==b['packet_id'],'Packet or mapping changed')
    d=load(decisions); check(d['protocol']==PROTOCOL and d['packet_id']==p['packet_id'] and isinstance(d['reviewer'],str) and d['reviewer'].strip(),'Wrong scores packet')
    rs=d['rows']; check(len(rs)==len(mp) and {r['response_id'] for r in rs}==set(mp),'Wrong response inventory')
    updates={}
    for r in rs:
        cid=mp[r['response_id']]; q=pool.q[pool.cells[cid]['probe_id']]; j=r['judgments']
        check(set(j)==set(q['rubric']) and isinstance(r['notes'],str) and r['notes'].strip(),'Wrong criterion set or notes')
        updates[cid]=dict(status='scored',interval=score_interval(j),judgments=j,notes=r['notes'],reviewer=d['reviewer'],packet_id=p['packet_id'])
    before=report(pool,s,core)['weighted_gap']
    for cid,u in updates.items(): s['cells'][cid].update(u)
    after=report(pool,s,core)['weighted_gap']; check(after<=before+EPS,'Certificate gap increased')
    save(bd/'score_decisions.json',d); b.update(status='closed',scores_sha256=sha(decisions.read_bytes()),gap_before=before,gap_after=after); save(out/'state.json',s)
    print('Scored batch',b['number'],'gap:',before,'->',after,flush=True)

def selftest(core=None):
    assert score_interval({'a':'yes','b':'uncertain'})==[.5,1.]
    assert score_interval({'a':'no','b':'uncertain'})==[0.,.5]
    assert score_interval({'a':'no','b':'yes'})==[.5,.5]
    assert score_interval({'a':'uncertain','b':'uncertain'})==[0.,1.]
    d=domain(np.array([0,3,3,9])); assert abs(sum(x[2] for x in d)-1)<EPS and len(d)==3
    if core:
        L=np.zeros((4,3)); H=np.ones((4,3)); mask=np.zeros_like(L,dtype=bool)
        z=choose_batch(core,L,H,d,mask,4); assert len(z)==len(set(z))==4
        assert z[0]==tuple(core.select(L,H,d,RHO,'shared_budget_witness'))
        mask[z[0]]=True; assert z[0] not in choose_batch(core,L,H,d,mask,3)
        old=core.state(L,H,d,RHO)[0]; L[0,0]=.5; H[0,0]=.5; new=core.state(L,H,d,RHO)[0]
        assert all(y[5]-y[6]<=x[5]-x[6]+EPS for x,y in zip(old,new))
        print('Core tests passed: first-cell parity, batch uniqueness, exclusion, certificate monotonicity.')
    print('Local tests passed: interval scoring and budget weights.')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',nargs='?',choices=['run','score','status']); p.add_argument('--self-test',action='store_true'); p.add_argument('--core-dir',type=Path,default=Path('results/memgallery/certified_replay_design')); p.add_argument('--pool',type=Path); p.add_argument('--output',type=Path); p.add_argument('--scores',type=Path); p.add_argument('--batch-size',type=int,default=5); p.add_argument('--max-calls',type=int,default=10); p.add_argument('--url',default='http://127.0.0.1:11434'); p.add_argument('--timeout',type=int,default=600); p.add_argument('--plan',action='store_true'); a=p.parse_args()
    if a.self_test and not (a.core_dir/'evaluate_bamo_certified_replay.py').is_file(): selftest(); return
    sys.path.insert(0,str(a.core_dir.resolve())); import evaluate_bamo_certified_replay as core
    check(abs(core.RHO-RHO)<EPS,'Core radius mismatch')
    if a.self_test: selftest(core); return
    check(a.action and a.pool and a.output and 1<=a.batch_size<=100 and 1<=a.max_calls<=100,'Missing/invalid arguments')
    pool=Pool(a.pool)
    check(not a.output.resolve().is_relative_to(a.pool.resolve()),'Output must be separate from locked pool')
    if a.plan:
        check(a.action=='run','Plan only supported for run'); s=get_state(pool,core,a.output); report(pool,s,core)
        if pending(s): print('Pending batch:',pending(s)['number'],pending(s)['status']); return
        L,H,mask=bounds(pool,s); k=max(0,min(a.batch_size,a.max_calls-len(s['cells']))); print('Plan:',[pool.cid(i,j) for i,j in choose_batch(core,L,H,pool.domain,mask,k)],'; no model calls'); return
    if a.action!='run': check((a.output/'state.json').exists(),'Run state missing')
    with locked(a.output):
        s=get_state(pool,core,a.output)
        if a.action=='run': infer(a,pool,core,a.output,s)
        elif a.action=='score': check(a.scores is not None,'Missing --scores'); ingest(pool,s,core,a.output,a.scores)
        report(pool,s,core,a.output)

if __name__=='__main__': main()
