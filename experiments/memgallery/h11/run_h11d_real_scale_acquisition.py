#!/usr/bin/env python3
"""H11d.3c prospective support-only acquisition. Local Ollama, blind scoring rounds.
No automatic retries, no full oracle, no heldout or target QA reads.
"""
from __future__ import annotations
import argparse, base64, collections, fcntl, hashlib, importlib.util, json, os, random, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
import numpy as np

BASE=Path('results/memgallery'); POOL=BASE/'h11d_real_scale_pilot_v1'; LOCK=BASE/'h11d_real_scale_evidence_lock_v1'; OUT=BASE/'h11d_real_scale_acquisition_v1'
PROTOCOL='bamo-h11d-real-scale-acquisition-v1'; MODEL='qwen3.5:27b'; DIGEST='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
OPTIONS=dict(temperature=0,seed=2026,num_ctx=8192,num_predict=512)
POOL_MAN='a36c3922cc4f244771e4b41005687e373ad1b2a99bfb3e4946e5649f5b82cd61'; POOL_SUM='7e0f299e24c83f3d54e30d6eeba977aaed60547331e86db11093d89405c7bb36'; ANN='dc2c163e65199599eedf2f217c50d55e3ecbb8ff217b316cb398073bff1f6623'; LOCK_SCRIPT='d916c34d28d1b7f20de500e7691d38a4817ae7553268a458d2787bcd9b03b313'
PINS={'a':('h11/replay_h11_certificate_acquisition.py','49f3cf23391cf2353d1f266df3b6e8c8b9305f55710ef94386f02b47d74c7d27'),'d':('h11/benchmark_h11d_scalable_certificate.py','881fc37c235eb52042ec0a70b2eef7150a57be1837750bb99d4d4c9dbe41cc31'),'x':('h11/benchmark_h11d_cross_budget_acquisition.py','f69f4248bdd7a8e6ea283c9a9d8a54cd04e33b2013b23cef2b696915ac4fc1dc'),'h7':('h8/prepare_h7_allocation_pools.py','202771d5ad6abd43eaaf72c1e61d64418ae42ed0e686f3cb34484f3fbe21c56b')}
EPS=1e-10; RHO=.5; METHODS=['random','singleton_priority','active_witness','coupled_expected_shared']; EPISODES={'h11dep03':3,'h11dep05':5,'h11dep07':7}; CAP=120; MAX=141
RULE='Judge the single requested visual fact using the fixed reference and scoring key. yes: correct fact, including semantic paraphrases; no: wrong, absent, contradicted or explicitly insufficient answer; uncertain: genuinely ambiguous answer. Do not infer allocation or method. A single atomic fact is binary, with uncertain represented by [0,1].'

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def read(p):return json.loads(Path(p).read_bytes())
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write((json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode());f.flush();os.fsync(f.fileno());tmp=f.name
    os.replace(tmp,p)
def load_helper(root,key,reference=None):
    rel,pin=PINS[key];p=(Path(reference)/Path(rel).name if reference else root/'experiments/memgallery'/rel);req(digest(p)==pin,'Helper hash mismatch '+str(p));spec=importlib.util.spec_from_file_location('h11d3_'+key,p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def verify_dir(p,expected=None):
    if expected:req(digest(p/'manifest.json')==expected,'Manifest SHA mismatch '+str(p))
    man=read(p/'manifest.json');actual={f.relative_to(p).as_posix():digest(f) for f in p.rglob('*') if f.is_file() and f!=p/'manifest.json'};req(man==actual,'Manifest inventory/hash mismatch '+str(p));return man

def inputs(root):
    pool=root/POOL;lock=root/LOCK;verify_dir(pool,POOL_MAN);verify_dir(lock);req(digest(pool/'summary.json')==POOL_SUM,'Pool summary mismatch');s=read(lock/'summary.json')
    for k,v in dict(status='support_probes_locked',pool_manifest_sha256=POOL_MAN,pilot_summary_sha256=POOL_SUM,annotation_sha256=ANN,script_sha256=LOCK_SCRIPT,complete_episodes=list(EPISODES),eligible_support_probes=15,future_max_unique_reward_calls=141,reward_calls_authorized=0,model_calls=0,independent_review=False,target_qa_fields_used=0,validation_test_dialogue_files_opened=0).items():req(s.get(k)==v,'Lock summary mismatch '+k)
    # Reconstruct first-valid probes from the exact annotation provenance; no future QA.
    ann=read(lock/'annotations_and_review.json');req(sha(canon(ann))=='66896357dbe76387b2244e7975442d76d0b67de3c76ecb1c583018cda39fe734','Canonical annotation hash mismatch');req(ann['packet_sha256']==s['packet_sha256'] and ann['pilot_summary_sha256']==POOL_SUM,'Annotation provenance');qs=read(lock/'locked_support_probes.json');req(len(qs)==15,'Probe count')
    template={(r['annotation_id'],r['slot']):r for r in ann['annotations']};reviews={(r['annotation_id'],r['slot']):r for r in ann['reviews']};eps={}
    for a,m in EPISODES.items():
        h=read(pool/a/'history.json');arms=read(pool/a/'allocations.json');b=read(pool/a/'budgets.json');cal=read(pool/a/'calibration_states.json');probes=sorted([q for q in qs if q['episode_alias']==a],key=lambda q:q['image_id']);ids=[f'i{i:03d}' for i in range(1,m+1)];A=[r['allocation'] for r in arms];cost=[r['memory_bytes'] for r in arms]
        req(len(A)==len(set(A))==3**m and len(probes)==m and [q['image_id'] for q in probes]==ids and [r['image_id'] for r in h['images']]==ids,'Episode shape');req(list(zip(cost,A))==sorted(zip(cost,A)) and all(len(z)==m and set(z)<={'D','L','M'} for z in A),'Allocation order')
        for j,q in enumerate(probes):
            r=template[q['annotation_id'],q['slot']];v=reviews[q['annotation_id'],q['slot']];req(q['slot']==1 and r['status']=='OK' and v['verdict']=='pass' and q['role']=='support' and q['original_sha256']==h['images'][j]['sha256'],'Probe lock mismatch');req(q['reference_answer']==r['reference_answer'] and q['scoring_key']==r['scoring_key'] and q['question']==f'For historical image {ids[j]}, {r["question"][:1].lower()+r["question"][1:]}','Probe text mismatch');req(cal[ids[j]]==['D'*m,'D'*j+'L'+'D'*(m-j-1),'D'*j+'M'+'D'*(m-j-1)],'Calibration mismatch')
        ends=[r['end'] for r in b['nodes']];w=[r['width']/b['span'] for r in b['nodes']];req(ends[-1]==len(A) and abs(sum(w)-1)<1e-12 and w[-1]==0,'Budget weights');req(ends==np.searchsorted(cost,[r['budget'] for r in b['nodes']],side='right').tolist(),'Budget prefix');eps[a]=dict(A=A,cost=cost,ends=ends,w=w,cal=cal,probes=probes,history=h,m=m)
    helpers={k:load_helper(root,k) for k in PINS};req(helpers['h7'].MODEL==MODEL and helpers['h7'].DIGEST==DIGEST and helpers['h7'].OPTIONS==OPTIONS,'H7 options changed');return eps,helpers,dict(pool_manifest=POOL_MAN,pool_summary=POOL_SUM,evidence_manifest=digest(lock/'manifest.json'),evidence_summary=digest(lock/'summary.json'),script=digest(Path(__file__)),helpers={k:v[1] for k,v in PINS.items()})

def cellid(a,z,j):return f'{a}__{z}__q{j:02d}'
def decode(cid):a,z,j=cid.split('__');return a,z,int(j[1:])
def calibration(eps):return [cellid(a,z,j) for a,e in eps.items() for j,q in enumerate(e['probes']) for z in e['cal'][q['image_id']]]
def body(root,e,a,z,j,h7):
    q=e['probes'][j];h=e['history'];ids=[];imgs=[]
    for im,s in zip(h['images'],z):
        if s=='D':continue
        lv=im['levels'][s];raw=(root/POOL/a/lv['asset']).read_bytes();req(sha(raw)==lv['sha256'] and len(raw)==lv['bytes'],'Image payload mismatch');ids.append(im['image_id']);imgs.append(base64.b64encode(raw).decode('ascii'))
    msg=dict(role='user',content=h7.render(h['rounds'],h['rounds'],ids,q['question']))
    if imgs:msg['images']=imgs
    return dict(model=MODEL,stream=False,think=False,messages=[msg],options=OPTIONS)

def group_box(L,H):
    r=np.concatenate([L,H],axis=1);rows,g=np.unique(r,axis=0,return_inverse=True);return rows,g

def witness_scores(L,H,p,ends,w):
    """H11a witness mass exactly in real arithmetic, grouping identical intervals.
    Multiplicity is NOT capped here; every tied action gets its original share.
    """
    n,q=L.shape;r,g=group_box(L,H);K=len(r);l,h=r[:,:q],r[:,q:];result=np.zeros_like(L);counts=np.zeros(K,int);prev=0
    for end,wb in zip(ends,w):
        counts+=np.bincount(g[prev:end],minlength=K);prev=end
        if not wb:continue
        groups=np.flatnonzero(counts);c=counts[groups];k=len(c);s=np.zeros((k,q));idx=np.arange(k)
        for d in (h[groups][None,:,:]-l[groups][:,None,:],l[groups][None,:,:]-h[groups][:,None,:]):
            C=(1-RHO)*(d@p)+RHO*d.max(axis=2);mult=np.broadcast_to(c,(k,k)).copy();mult[idx,idx]-=1
            rmax=np.maximum(0,np.where(mult>0,C,-np.inf).max(axis=1));aa=np.isclose(rmax,rmax.min(),atol=EPS,rtol=0);na=int(c@aa)
            bb=np.isclose(C,rmax[:,None],atol=EPS,rtol=0)&(mult>0);nb=(mult*bb).sum(axis=1)+np.isclose(rmax,0,atol=EPS,rtol=0)
            worst=np.isclose(d,d.max(axis=2,keepdims=True),atol=EPS,rtol=0);mass=(1-RHO)*p+RHO*worst/worst.sum(axis=2,keepdims=True)
            mass*=np.where(aa,wb/(na*nb),0)[:,None,None]*bb[:,:,None]
            s+=(mass*mult[:,:,None]).sum(axis=1)+(mass*mult.T[:,:,None]).sum(axis=0)
        expand=np.zeros((K,q));expand[groups]=s;result[:end]+=expand[g[:end]]
    return result

def cert(L,H,p,ends,w,d):
    rows,g=group_box(L,H);q=L.shape[1];counts=collections.Counter();cache={};prev=0;out=[];chosen=[];first={}
    for end in ends:
        for i in range(prev,int(end)):
            gi=int(g[i]);counts[gi]=min(3,counts[gi]+1);first.setdefault(gi,i)
        prev=int(end);key=tuple(sorted(counts.items()))
        if key not in cache:
            r=np.repeat(np.stack([rows[k] for k,v in key]),[v for k,v in key],axis=0);v,_=d.solve(r[:,:q],r[:,q:],p,RHO);off=0;values={}
            for k,c in key:values[k]=float(v[off]);off+=c
            vmin=min(values.values());gi=min((k for k,v in values.items() if v<=vmin+EPS),key=lambda k:first[k]);cache[key]=(vmin,first[gi],values[gi])
        out.append(cache[key][0]);chosen.append((cache[key][1],cache[key][2]))
    return dict(weighted_certificate=float(np.dot(w,out)),max_certificate=float(max(out)),terminal_certificate=float(out[-1]),weighted_selected_certificate=float(np.dot(w,[v for i,v in chosen])),max_selected_certificate=float(max(v for i,v in chosen)),kernel_calls=len(cache),decisions=[dict(index=i,certificate=v) for i,v in chosen])

def worker(data,helpers):
    L=np.array(data['L']);H=np.array(data['H']);seen=np.array(data['seen'],bool);p=np.array(data['p']);ends=np.array(data['ends']);w=np.array(data['w']);prior=np.array(data['prior']);method=data['method']
    if method=='certificate':return cert(L,H,p,ends,w,helpers['d'])
    unknown=~seen;req(unknown.any(),'No candidates');stats={}
    if method=='random':
        ij=np.argwhere(unknown);rng=np.random.default_rng(0)
        # Reproduce the fixed seed sequence; row-major candidates change as observations arrive.
        for size in data['random_sizes']:rng.integers(size)
        cell=ij[rng.integers(len(ij))];stats['random_candidate_count']=len(ij)
    elif method=='singleton_priority':cell=np.unravel_index(np.argmax(np.where(unknown,prior,-np.inf)),L.shape)
    elif method=='active_witness':
        v=np.where(unknown,witness_scores(L,H,p,ends,w)*(H-L),-np.inf);cell=np.unravel_index(np.flatnonzero(v.ravel()>=v.max()-EPS)[0],L.shape)
    elif method=='coupled_expected_shared':
        cell,obj,stats,_=helpers['x'].expected(L,H,p,RHO,ends,w,unknown,prior,helpers['d']);stats['predicted_next_objective']=obj
    else:raise ValueError(method)
    cell=tuple(map(int,cell));req(unknown[cell],'Repeated cell');return dict(cell=list(cell),stats=stats)

def timed_worker(root,data):
    t=time.monotonic()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'input.json';save(f,data)
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
            r=subprocess.run([sys.executable,str(Path(__file__).resolve()),'_worker','--root',str(root),'--worker-input',str(f)],capture_output=True,text=True,timeout=CAP,env=env,check=True)
            return dict(status='ok',seconds=time.monotonic()-t,result=json.loads(r.stdout))
    except subprocess.TimeoutExpired:return dict(status='timeout',seconds=time.monotonic()-t)
    except subprocess.CalledProcessError as e:return dict(status='worker_error',seconds=time.monotonic()-t,error=e.stderr[-2000:])

def make_state(eps,s):
    return dict(protocol=PROTOCOL,plan_id=s,records={},batches=[],methods={a+'__'+m:dict(episode=a,method=m,steps=[],checkpoints={},status='active') for a in eps for m in METHODS})
def observed(e,a,method,st):
    A=e['A'];m=e['m'];L=np.zeros((len(A),m));H=np.ones_like(L);seen=np.zeros_like(L,bool);prior=np.empty_like(L);ids=[cellid(a,z,j) for j,q in enumerate(e['probes']) for z in e['cal'][q['image_id']]]+[r['cell_id'] for r in method['steps']]
    for cid in ids:
        aa,z,j=decode(cid);req(aa==a,'Cross-episode cell');rec=st['records'][cid];req(rec['status'] in ('scored','failed','context_flagged','interrupted'),'Unclosed observation');i=A.index(z);L[i,j],H[i,j]=rec.get('reward_interval',[0,1]);seen[i,j]=True
    for j,q in enumerate(e['probes']):
        v={s:(L[A.index(z),j]+H[A.index(z),j])/2 for s,z in zip('DLM',e['cal'][q['image_id']])};prior[:,j]=[v[z[j]] for z in A]
    return dict(L=L.tolist(),H=H.tolist(),seen=seen.tolist(),p=[1/m]*m,ends=e['ends'],w=e['w'],prior=prior.tolist(),random_sizes=[r['selection']['result']['stats']['random_candidate_count'] for r in method['steps']] if method['method']=='random' else [])

def api(endpoint,body=None,timeout=900):
    r=urllib.request.Request('http://127.0.0.1:11434'+endpoint,data=None if body is None else canon(body),headers={'Content-Type':'application/json'});return json.load(urllib.request.urlopen(r,timeout=timeout))
def health():
    ms=[x for x in api('/api/tags',timeout=30)['models'] if MODEL in (x.get('name'),x.get('model'))];req(len(ms)==1 and ms[0]['digest']==DIGEST,'Local model digest mismatch')

def score_interval(v):
    req(v in ('yes','no','uncertain'),'Invalid judgment');return {'yes':[1,1],'no':[0,0],'uncertain':[0,1]}[v]

def scoring_key(q,answer):return sha(canon({k:q[k] for k in ('question','reference_answer','scoring_key')}|{'answer':answer}))
def packet(st,b,eps):
    ids=[k for k in b['cells'] if st['records'][k]['status']=='answered'];random.Random(20261204+b['number']).shuffle(ids);mapping={f'R{i:03d}':k for i,k in enumerate(ids,1)};answers=[]
    for rid,cid in mapping.items():
        a,z,j=decode(cid);q=eps[a]['probes'][j];answers.append(dict(response_id=rid,question=q['question'],reference_answer=q['reference_answer'],scoring_key=q['scoring_key'],answer=st['records'][cid]['answer']))
    p=dict(protocol=PROTOCOL,batch=b['number'],scoring_rule=RULE,answers=answers);p['packet_id']=sha(canon(p));return p,mapping

def ingest(st,b,eps,out,path):
    req(b['status']=='awaiting_scores','No scoring batch');p,mapping=packet(st,b,eps);bd=out/f'batch_{b["number"]:02d}';req(read(bd/'scoring_packet.json')==p and read(bd/'mapping_private.json')==mapping,'Scoring packet changed');d=read(path);req(d['protocol']==PROTOCOL and d['packet_id']==p['packet_id'] and isinstance(d['reviewer'],str) and d['reviewer'].strip(),'Score provenance');rr={r['response_id']:r for r in d['rows']};req(len(rr)==len(d['rows'])==len(mapping) and set(rr)==set(mapping),'Score inventory');known={}
    for cid,r in st['records'].items():
        if r['status']=='scored':a,z,j=decode(cid);known[scoring_key(eps[a]['probes'][j],r['answer'])]=r['judgment']
    updates={}
    for rid,cid in mapping.items():
        row=rr[rid];req(isinstance(row['notes'],str) and row['notes'].strip(),'Missing score note');v=row['judgment'];iv=score_interval(v);a,z,j=decode(cid);k=scoring_key(eps[a]['probes'][j],st['records'][cid]['answer']);req(k not in known or known[k]==v,'Identical answer scored inconsistently');known[k]=v;updates[cid]=dict(status='scored',reward_interval=iv,judgment=v,notes=row['notes'],reviewer=d['reviewer'],packet_id=p['packet_id'])
    save(bd/'score_decisions.json',d)
    for cid,u in updates.items():st['records'][cid].update(u)
    b['status']='closed';save(out/'state.json',st)

def next_batch(root,eps,st,out):
    if not st['batches']:cells=calibration(eps);number=0
    else:
        number=len(st['batches']);req(st['batches'][-1]['status']=='closed','Previous batch open');cells=[]
        for key,m in st['methods'].items():
            if m['status']!='active':continue
            a=m['episode'];e=eps[a];step=len(m['steps']);req(step==number-1,'Round mismatch');data=observed(e,a,m,st)
            if str(step) not in m['checkpoints']:
                print(a,m['method'],'certificate step',step,flush=True);c=timed_worker(root,data|{'method':'certificate'});m['checkpoints'][str(step)]=c
            c=m['checkpoints'][str(step)]
            if c['status']!='ok':m['status']='certificate_'+c['status'];continue
            if step==8:m['status']='complete';continue
            print(a,m['method'],'selection step',step+1,flush=True);sel=timed_worker(root,data|{'method':m['method']})
            if sel['status']!='ok':m['status']='selection_'+sel['status'];m['selection_failure']=sel;continue
            i,j=sel['result']['cell'];cid=cellid(a,e['A'][i],j);m['steps'].append(dict(cell_id=cid,selection=sel,cache_hit_before_batch=cid in st['records']));cells.append(cid)
        # Do not persist partial selections during round planning; state commit below includes full batch.
        if not cells:save(out/'state.json',st);return None
    unique=list(dict.fromkeys(cells));new=[cid for cid in unique if cid not in st['records']];req(len(st['records'])+len(new)<=MAX,'Call cap exceeded')
    for cid in new:st['records'][cid]=dict(status='queued')
    b=dict(number=number,logical_cells=cells,cells=new,status='queued');st['batches'].append(b);save(out/'state.json',st);return b

def run_batch(root,eps,h7,st,b,out,limit):
    req(b['status']=='queued','Score previous batch before continuing');req(not any(r['status']=='started' for r in st['records'].values()),'Interrupted reservation; use recover');issued=0
    if any(st['records'][k]['status']=='queued' for k in b['cells']):health()
    for cid in b['cells']:
        r=st['records'][cid]
        if r['status']!='queued':continue
        if issued>=limit:break
        a,z,j=decode(cid);payload=body(root,eps[a],a,z,j,h7);r.update(status='started',request_sha256=sha(canon(payload)));save(out/'state.json',st);issued+=1;t=time.monotonic()
        try:
            raw=api('/api/chat',payload);rp=out/'raw'/f'{cid}.json';save(rp,raw);r['raw_sha256']=digest(rp);pt=raw.get('prompt_eval_count');gt=raw.get('eval_count');answer=raw.get('message',{}).get('content');req(raw.get('model')==MODEL and raw.get('done') is True and isinstance(answer,str) and answer.strip() and type(pt) is int and type(gt) is int and pt>=0 and gt>=0,'Response contract');flag=pt==0 or pt>=7680 or pt+gt>=8192 or gt>=512 or raw.get('done_reason')!='stop';r.update(status='context_flagged' if flag else 'answered',answer=answer,prompt_tokens=pt,generated_tokens=gt,done_reason=raw.get('done_reason'))
        except Exception as e:r.update(status='failed',error=repr(e))
        r['seconds']=time.monotonic()-t;save(out/'state.json',st);print(cid,r['status'],flush=True)
        if r['status']!='answered':print('Anomaly retained, no retry. Run again to continue other queued cells.',flush=True);return
    if any(st['records'][k]['status']=='queued' for k in b['cells']):return
    p,mapping=packet(st,b,eps)
    if mapping:
        bd=out/f'batch_{b["number"]:02d}';save(bd/'scoring_packet.json',p);save(bd/'mapping_private.json',mapping);b['status']='awaiting_scores';print('Upload only:',bd/'scoring_packet.json',flush=True)
    else:b['status']='closed'
    save(out/'state.json',st)

def validate_state(st,eps,out):
    req(st['protocol']==PROTOCOL and len(st['records'])<=MAX and len(st['batches'])<=9,'Ledger limits')
    seen=set();counts=collections.Counter();records=st['records']
    for i,b in enumerate(st['batches']):
        req(b['number']==i and b['status'] in ('queued','awaiting_scores','closed') and (i==len(st['batches'])-1 or b['status']=='closed'),'Batch order/status')
        logical=b['logical_cells'];expected=[cid for cid in dict.fromkeys(logical) if cid not in seen];req(b['cells']==expected,'Physical cache inventory');seen.update(expected)
        if i==0:req(logical==calibration(eps),'Calibration ledger mismatch')
        else:
            expected_logical=[m['steps'][i-1]['cell_id'] for m in st['methods'].values() if len(m['steps'])>=i];req(collections.Counter(logical)==collections.Counter(expected_logical),'Method/batch linkage');counts.update(logical)
        for cid in b['cells']:
            r=records[cid];req(r['status'] in ('queued','started','answered','scored','failed','context_flagged','interrupted'),'Record status')
            if b['status']=='closed':req(r['status'] in ('scored','failed','context_flagged','interrupted'),'Unclosed record')
            if 'raw_sha256' in r:req(digest(out/'raw'/f'{cid}.json')==r['raw_sha256'],'Raw response hash mismatch')
            if r['status']=='scored':req(r['reward_interval']==score_interval(r['judgment']),'Reward interval mismatch')
    req(seen==set(records),'Orphan record')
    req(set(st['methods'])=={a+'__'+m for a in eps for m in METHODS},'Method inventory')
    for key,m in st['methods'].items():
        a=m['episode'];e=eps[a];req(key==a+'__'+m['method'] and len(m['steps'])<=8,'Method identity or cap');own=[r['cell_id'] for r in m['steps']];req(len(own)==len(set(own)) and not set(own)&set(calibration({a:e})),'Repeat method acquisition')
        for cid in own:
            aa,z,j=decode(cid);req(aa==a and z in e['A'] and 0<=j<e['m'],'Cell outside method scope')

def status(st,out):
    rec=st['records'];methods=[]
    for key,m in st['methods'].items():
        c={k:{**{z:v[z] for z in ('status','seconds')},**({z:x for z,x in v['result'].items() if z!='decisions'} if v['status']=='ok' else {})} for k,v in m['checkpoints'].items()};cal=[cid for cid in st['batches'][0]['logical_cells'] if decode(cid)[0]==m['episode']] if st['batches'] else [];own=[r['cell_id'] for r in m['steps']];logical=[rec[cid] for cid in cal+own if cid in rec];attempted=[r for r in logical if r['status']!='queued'];methods.append(dict(episode=m['episode'],method=m['method'],status=m['status'],logical_calibration_cells=len(cal),logical_additional_calls=len(own),logical_attempted_cells=len(attempted),logical_score_intervals=dict(collections.Counter(r['status'] for r in attempted)),logical_inference_cost={k:dict(known_sum=sum(r.get(k,0) for r in attempted),missing_or_unknown=sum(k not in r for r in attempted)) for k in ('prompt_tokens','generated_tokens','seconds')},checkpoints=c,certificate_seconds=sum(v['seconds'] for v in m['checkpoints'].values()),selection_seconds=sum(r['selection']['seconds'] for r in m['steps'])+m.get('selection_failure',{}).get('seconds',0)))
    done=all(m['status']!='active' for m in st['methods'].values()) and bool(st['batches']) and st['batches'][-1]['status']=='closed';s=dict(protocol=PROTOCOL,status='pilot_terminal' if done else 'pilot_in_progress',plan_id=st['plan_id'],physical_records=len(rec),physical_attempts=sum(r['status']!='queued' for r in rec.values()),record_statuses=dict(collections.Counter(r['status'] for r in rec.values())),batches=[dict(number=b['number'],status=b['status'],logical_cells=len(b['logical_cells']),new_cells=len(b['cells'])) for b in st['batches']],methods=methods,cost={k:dict(known_sum=sum(r.get(k,0) for r in rec.values()),missing_or_unknown=sum(r['status']!='queued' and k not in r for r in rec.values())) for k in ('prompt_tokens','generated_tokens','seconds')},annotation_review_labor_seconds=None,scoring_labor_seconds=None,context_certified=False,target_qa_fields_used=0,validation_test_dialogue_files_opened=0,scope='Prospective finite support pilot; no full oracle, no true excess regret or independent transfer claim.')
    save(out/'summary.json',s)
    if done:save(out/'manifest.json',{f.relative_to(out).as_posix():digest(f) for f in out.rglob('*') if f.is_file() and f.name not in ('.lock','manifest.json')})
    return s

def self_test(root,reference):
    h={k:load_helper(root,k,reference) for k in ('a','d','x')};rng=np.random.default_rng(82);checks=0
    for _ in range(35):
        L=rng.choice([0.,.5],(8,3));H=np.maximum(L,rng.choice([.5,1.],(8,3)));L[1:4]=L[0];H[1:4]=H[0];p=np.ones(3)/3;ends=np.arange(1,9);w=np.r_[np.ones(7)/7,0];s=witness_scores(L,H,p,ends,w)
        # Independent dense reference of H11a witness mass, with full multiplicities.
        ref=np.zeros_like(L)
        for k,wb in zip(ends,w):
            for C,D in ((h['a'].contrast(L,H,p,RHO),H[None,:,:]-L[:,None,:]),(h['a'].contrast(H,L,p,RHO),L[None,:,:]-H[:,None,:])):
                c=C[:k,:k];r=c.max(axis=1);aa=np.flatnonzero(np.isclose(r,r.min(),atol=EPS,rtol=0))
                for a in aa:
                    bb=np.flatnonzero(np.isclose(c[a],r[a],atol=EPS,rtol=0))
                    for b in bb:
                        if a==b:continue
                        d=D[a,b];worst=np.isclose(d,d.max(),atol=EPS,rtol=0);mass=((1-RHO)*p+RHO*worst/worst.sum())*wb/(len(aa)*len(bb));ref[a]+=mass;ref[b]+=mass
        req(np.allclose(s,ref,atol=1e-12,rtol=0),'Grouped witness mismatch');cc=cert(L,H,p,ends,w,h['d']);vals=[h['d'].solve(L[:k],H[:k],p,RHO)[0].min() for k in ends];req(abs(cc['weighted_certificate']-np.dot(w,vals))<1e-12 and abs(cc['max_certificate']-max(vals))<1e-12,'Certificate sweep mismatch');checks+=1
    req(score_interval('uncertain')==[0,1],'Interval error')
    import itertools
    alias='mock';A=[''.join(t) for t in itertools.product('DLM',repeat=2)];A.sort(key=lambda z:(sum('DLM'.index(v) for v in z),z));cost=[sum('DLM'.index(v) for v in z) for z in A];ends=np.searchsorted(cost,np.unique(cost),side='right').tolist();e=dict(m=2,A=A,ends=ends,w=[.25]*4+[0.],cal={'i001':['DD','LD','MD'],'i002':['DD','DL','DM']},probes=[dict(image_id='i001',question='Q1?',reference_answer='Yes.',scoring_key=['Yes']),dict(image_id='i002',question='Q2?',reference_answer='Yes.',scoring_key=['Yes'])]);eps={alias:e}
    # Fake completed answers only; no network and no claims about real scores.
    with tempfile.TemporaryDirectory() as td:
        out=Path(td);st=make_state(eps,'mock');b=next_batch(root,eps,st,out);req(len(b['cells'])==6,'Mock calibration count');
        for cid in b['cells']:st['records'][cid].update(status='answered',answer='Yes.')
        p,mapping=packet(st,b,eps);bd=out/'batch_00';save(bd/'scoring_packet.json',p);save(bd/'mapping_private.json',mapping);b['status']='awaiting_scores';dec=dict(protocol=PROTOCOL,packet_id=p['packet_id'],reviewer='mock',rows=[dict(response_id=rid,judgment='yes',notes='mock only') for rid in mapping]);save(out/'mock_scores.json',dec);ingest(st,b,eps,out,out/'mock_scores.json');validate_state(st,eps,out)
        base=observed(e,alias,st['methods'][alias+'__random'],st);req(np.asarray(base['seen']).sum()==6,'Calibration visibility')
        # Simulate one cached observation belonging solely to another method.
        cid=cellid(alias,'LL',0);st['records'][cid]=dict(status='scored',reward_interval=[0,0]);m=st['methods'][alias+'__singleton_priority'];m['steps'].append(dict(cell_id=cid));req(np.asarray(observed(e,alias,m,st)['seen']).sum()==7 and observed(e,alias,st['methods'][alias+'__random'],st)==base,'Cross-method leakage')
        st['records'].pop(cid);m['steps'].clear()
        original=globals()['timed_worker'];globals()['timed_worker']=lambda root,data:dict(status='ok',seconds=0.0,result=worker(data,h))
        try:
            b=next_batch(root,eps,st,out);req(len(b['logical_cells'])==4 and len(b['cells'])<=4,'Shared physical call accounting');validate_state(st,eps,out)
            for cid in b['cells']:st['records'][cid].update(status='interrupted',reward_interval=[0,1])
            b['status']='closed';validate_state(st,eps,out)
            for m in st['methods'].values():req(np.asarray(observed(e,alias,m,st)['seen']).sum()==7,'Interrupted attempted cell not charged')
            # Simulated next round: unknown intervals remain, attempted cells excluded.
            b2=next_batch(root,eps,st,out);req(len(b2['logical_cells'])==4,'Mock resumed round');validate_state(st,eps,out)
        finally:globals()['timed_worker']=original
    print(f'H11d.3c self-test passed: {checks} grouped witness/certificate comparisons, blind score ingestion, method-isolated cache, interrupted cell accounting and resumed round. No inference.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['self-test','plan','run','status','score','recover','_worker']);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--reference-dir',type=Path);p.add_argument('--worker-input',type=Path);p.add_argument('--decisions',type=Path);p.add_argument('--limit',type=int,default=141);args=p.parse_args();root=args.root.resolve()
    if args.command=='self-test':self_test(root,args.reference_dir);return
    if args.command=='_worker':print(json.dumps(worker(read(args.worker_input),{k:load_helper(root,k) for k in ('d','x')}),allow_nan=False));return
    eps,h,links=inputs(root);out=root/OUT;out.mkdir(parents=True,exist_ok=True)
    with open(out/'.lock','a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=dict(protocol=PROTOCOL,inputs=links,model=MODEL,model_digest=DIGEST,options=OPTIONS,rho=RHO,methods=METHODS,max_physical_attempts=MAX,common_calibration=calibration(eps),additional_steps=8,timeout_seconds=CAP,scoring_rule=RULE,witness_tie_rule='first row-major score within 1e-10 of max; grouped witness multiplicities uncapped',checkpoints='every step, 0..8',scope='Support-only, no full matrix, no true oracle, no target QA/test; physical cache only upon own selection')
        pid=sha(canon(plan));plan['plan_id']=pid
        if (out/'plan.json').exists():req(read(out/'plan.json')==plan,'Executable plan changed; do not overwrite')
        else:req(args.command=='plan','Run plan first');save(out/'plan.json',plan)
        if (out/'state.json').exists():st=read(out/'state.json');req(st['plan_id']==pid,'State mismatch')
        else:req(args.command=='plan','Missing state');st=make_state(eps,pid);save(out/'state.json',st)
        validate_state(st,eps,out)
        if args.command=='plan':print(json.dumps(dict(status='execution_plan_locked',plan_id=pid,common_calibration=45,max_physical_attempts=MAX,model_calls=0,reward_calls_authorized_for_run=MAX),indent=2));return
        if args.command=='recover':
            for r in st['records'].values():
                if r['status']=='started':r.update(status='interrupted',reward_interval=[0,1])
            save(out/'state.json',st)
        elif args.command=='score':req(args.decisions is not None and st['batches'],'Need --decisions and pending batch');ingest(st,st['batches'][-1],eps,out,args.decisions)
        elif args.command=='run':
            req(args.limit>0,'Invalid limit');b=st['batches'][-1] if st['batches'] else None
            if b and b['status']=='awaiting_scores':raise ValueError('Score pending batch first')
            if not b or b['status']=='closed':b=next_batch(root,eps,st,out)
            if b:run_batch(root,eps,h['h7'],st,b,out,args.limit)
        validate_state(st,eps,out)
        print(json.dumps(status(st,out),indent=2))
if __name__=='__main__':main()
