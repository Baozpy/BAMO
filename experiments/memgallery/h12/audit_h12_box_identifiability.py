#!/usr/bin/env python3
"""H12a: exact unobserved-action obstruction, from completed H11d.3 archive.
No inference, no data generation, no validation/test access. Optional local pool
adds byte-weighted per-budget obstruction audit. No changes to prior artifacts.
"""
import argparse, collections, csv, hashlib, itertools, json, math, statistics, zipfile
from pathlib import Path

BASE=Path('results/memgallery')
NAME='h11d_real_scale_acquisition_v1'
POOL='h11d_real_scale_pilot_v1'
MAN='8e9dd2f234c29da464ae91166d75cf61f9083bce98138230782a357cc0a5c829'
SUMMARY='572061c818ffa992ce9b86012998df5164ef04af7c2754a666ef1fea081ff3ea'
POOL_MAN='a36c3922cc4f244771e4b41005687e373ad1b2a99bfb3e4946e5649f5b82cd61'
METHODS=['random','singleton_priority','active_witness','coupled_expected_shared']
EPS={'h11dep03':3,'h11dep05':5,'h11dep07':7}
TOL=1e-10

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def canon(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def read(p): return json.loads(p.read_bytes())
def write(p,x): p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def lower_score(v,rho): return (1-rho)*sum(v)/len(v)+rho*min(v)
def decode(c): a,z,j=c.split('__'); return a,z,int(j[1:])
def auc(v): return (sum(v[1:-1])+(v[0]+v[-1])/2)/(len(v)-1)

def obstruction_sweep(A,ends,low,seen,rho,q):
    """For prefixes with >=2 entirely unobserved rows, C* is exact.
    Count a row as entirely unobserved only if no cell was attempted.
    This sufficient condition is conservative if attempted unknown intervals exist.
    """
    prior=0; unknown=0; best=0.; result=[]
    touched={z for z,j in seen}
    for end in ends:
        require(prior<end<=len(A),'Invalid budget prefix')
        for z in A[prior:end]:
            unknown+=int(z not in touched)
            best=max(best,lower_score(low.get(z,[0]*q),rho))
        result.append((unknown,1-best if unknown>=2 else None)); prior=end
    return result

def load_archive(path):
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None,'Corrupt archive')
        names=[n for n in z.namelist() if not n.endswith('/')];require(len(names)==len(set(names)),'Duplicate ZIP member')
        roots=[n[:-len('manifest.json')] for n in names if n.endswith('/manifest.json') or n=='manifest.json'];require(len(roots)==1,'Manifest root');p=roots[0]
        b=lambda n:z.read(p+n);j=lambda n:json.loads(b(n))
        require(sha(b('manifest.json'))==MAN and sha(b('summary.json'))==SUMMARY,'Archive pin mismatch');m=j('manifest.json')
        require(set(names)=={p+n for n in m}|{p+'manifest.json',p+'.lock'},'Archive inventory mismatch')
        require(all(sha(b(n))==h for n,h in m.items()),'Member hash mismatch');s=j('summary.json');st=j('state.json');plan=j('plan.json');pid=plan.pop('plan_id');require(pid==sha(canon(plan))==st['plan_id']==s['plan_id'],'Plan hash')
        require(s['status']=='pilot_terminal' and plan['rho']==.5 and plan['methods']==METHODS,'Unexpected protocol')
        seen=set(); history={}; dup=0; known={}; prior_hits=0; same_hits=0
        for i,batch in enumerate(st['batches']):
            require(batch['number']==i and batch['status']=='closed','Batch status');logical=batch['logical_cells'];new=list(dict.fromkeys(c for c in logical if c not in seen));require(len(logical)==(45 if i==0 else 12) and new==batch['cells'],'Batch ledger')
            prior_hits+=sum(c in seen for c in logical);same_hits+=sum(c not in seen for c in logical)-len(new);seen.update(new);history[i]=set(seen)
            d=f'batch_{i:02d}/';packet=j(d+'scoring_packet.json');dec=j(d+'score_decisions.json');mapping=j(d+'mapping_private.json');ph=packet.pop('packet_id');require(sha(canon(packet))==ph==dec['packet_id'] and packet['batch']==i,'Packet hash');rr={r['response_id']:r for r in dec['rows']};require(len(rr)==len(dec['rows'])==len(mapping)==len(packet['answers']) and set(mapping.values())==set(new) and set(rr)==set(mapping)=={r['response_id'] for r in packet['answers']},'Score inventory')
            for r in packet['answers']:
                rid=r['response_id'];cid=mapping[rid];rec=st['records'][cid];raw=j('raw/'+cid+'.json');v=rr[rid]['judgment'];require(v in ('yes','no') and rec['status']=='scored' and rec['judgment']==v and rec['packet_id']==ph and rec['reward_interval']==[int(v=='yes')]*2,'Reward mismatch');require(sha(b('raw/'+cid+'.json'))==rec['raw_sha256'] and raw['message']['content']==rec['answer']==r['answer'],'Raw answer mismatch');require(raw['prompt_eval_count']==rec['prompt_tokens'] and raw['eval_count']==rec['generated_tokens'],'Token mismatch');k=canon({x:r[x] for x in ('question','reference_answer','scoring_key','answer')});dup+=int(k in known);require(k not in known or known[k]==v,'Repeated answer inconsistent');known[k]=v
        require(len(history)==9 and len(seen)==117 and seen==set(st['records']),'Physical ledger mismatch')
    return plan,st,s,history,dict(manifest_files=len(m),physical_records=len(seen),repeated_answer_instances=dup,prior_round_cache_hits=prior_hits,same_round_duplicate_calls=same_hits)

def load_pool(root):
    d=root/BASE/POOL;p=d/'manifest.json';require(sha(p.read_bytes())==POOL_MAN,'Pool manifest pin');m=read(p);actual={f.relative_to(d).as_posix():sha(f.read_bytes()) for f in d.rglob('*') if f.is_file() and f!=p};require(m==actual,'Pool inventory/hash mismatch');out={}
    for ep,q in EPS.items():
        arms=read(d/ep/'allocations.json');b=read(d/ep/'budgets.json');A=[r['allocation'] for r in arms];cost=[r['memory_bytes'] for r in arms];ends=[r['end'] for r in b['nodes']];width=[r['width'] for r in b['nodes']];bud=[r['budget'] for r in b['nodes']];require(len(A)==len(set(A))==3**q and list(zip(cost,A))==sorted(zip(cost,A)) and A[0]=='D'*q and A[-1]=='M'*q,'Allocation order');require(ends==[sum(c<=x for c in cost) for x in bud] and sum(width)==b['span']>0 and width[-1]==0,'Budget inventory');out[ep]=(A,ends,width,bud,b['span'])
    return out

def audit(archive,pool):
    plan,st,s,history,meta=load_archive(archive);rows=[];budget_rows=[];methods=[];rho=plan['rho'];maxerr=0.;max_prefix_err=0.;checks=0
    require(set(st['methods'])=={ep+'__'+m for ep in EPS for m in METHODS},'Method inventory')
    for key,m in st['methods'].items():
        ep=m['episode'];q=EPS[ep];require(key==ep+'__'+m['method'] and len(m['steps'])==8 and m['status']=='complete','Method termination');own={c for c in plan['common_calibration'] if decode(c)[0]==ep};curves=[]
        for t in range(9):
            if t:
                step=m['steps'][t-1];c=step['cell_id'];require(c not in own and decode(c)[0]==ep and c in st['batches'][t]['logical_cells'] and step['selection']['status']=='ok','Method ledger');require(step['cache_hit_before_batch']==(c in history[t-1]),'Cache chronology');own.add(c)
            require(own<=history[t],'Future reward access in ledger');low={};seen=set()
            for c in own:
                _,a,j=decode(c);require(len(a)==q and set(a)<=set('DLM') and 0<=j<q,'Cell shape');low.setdefault(a,[0]*q)[j]=st['records'][c]['reward_interval'][0];seen.add((a,j))
            unknown=3**q-len(low);require(unknown>=2,'Terminal obstruction condition false');pred=1-max(lower_score(v,rho) for v in low.values());checkpoint=m['checkpoints'][str(t)];require(checkpoint['status']=='ok','Certificate failure');r=checkpoint['result'];err=abs(pred-r['terminal_certificate']);require(err<=TOL,'Terminal theorem mismatch');maxerr=max(maxerr,err);curves.append(r['weighted_certificate']);row=dict(episode=ep,method=m['method'],step=t,observed_cells=len(own),entirely_unobserved_allocations=unknown,terminal_certificate=r['terminal_certificate'],terminal_formula=pred,weighted_certificate=r['weighted_certificate'],max_certificate=r['max_certificate'])
            if pool:
                A,ends,width,bud,span=pool[ep];sweep=obstruction_sweep(A,ends,low,seen,rho,q);decisions=r['decisions'];require(len(sweep)==len(decisions),'Budget decisions length');covered=0;weighted=0.;ncover=0
                for B,e,w,(u,v),d in zip(bud,ends,width,sweep,decisions):
                    if v is not None:
                        err=abs(v-d['certificate']);require(err<=TOL,'Prefix theorem mismatch');max_prefix_err=max(max_prefix_err,err);checks+=1;covered+=w;weighted+=w*v; ncover+=1
                    budget_rows.append(dict(episode=ep,method=m['method'],step=t,budget_bytes=B,feasible_allocations=e,width=w,entirely_unobserved_allocations=u,obstruction_applicable=v is not None,formula_certificate=v,selected_certificate=d['certificate']))
                row.update(obstruction_budget_nodes=ncover,obstruction_byte_fraction=covered/span,obstruction_weighted_contribution=weighted/span)
            rows.append(row)
        methods.append(dict(episode=ep,method=m['method'],certificate_auc=auc(curves),initial=curves[0],final=curves[-1],relative_reduction=1-curves[-1]/curves[0]))
    for t in range(1,9): require(collections.Counter(m['steps'][t-1]['cell_id'] for m in st['methods'].values())==collections.Counter(st['batches'][t]['logical_cells']),'Method/batch linkage')
    macro={m:{k:statistics.mean(x[k] for x in methods if x['method']==m) for k in ('certificate_auc','initial','final')} for m in METHODS}
    result=dict(status='box_identifiability_audit_complete',scope='Finite support interval-box obstruction; no future-task transfer certificate.',archive_manifest_sha256=MAN,archive_summary_sha256=SUMMARY,**meta,terminal_checks=len(rows),terminal_max_abs_error=maxerr,full_budget_audit=bool(pool),prefix_checks=checks,prefix_max_abs_error=max_prefix_err if pool else None,macro=macro,model_calls=0,reward_calls=0,context_certified=False)
    return result,rows,methods,budget_rows

def csvfile(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def self_test():
    A=['DD','DL','LD','LL'];low={'DD':[1,0]};seen={('DD',0)};v=obstruction_sweep(A,[1,2,3,4],low,seen,.5,2);require(v==[(0,None),(1,None),(2,.75),(3,.75)],'Sweep test')
    v=obstruction_sweep(A,[2,4],{'DD':[1,1]}, {('DD',0),('DD',1)},.5,2);require(v==[(1,None),(3,0.)],'All-correct test')
    print('H12a self-test passed: unknown-row threshold, prefix sweep, exact lower-score formula. No model calls.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['self-test','run']);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--archive',type=Path);p.add_argument('--archive-only',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if a.command=='self-test':self_test();return
    archive=a.archive or a.root/BASE/(NAME+'.zip');out=a.output or a.root/BASE/'h12_box_identifiability_v1';require(not out.exists(),'Output already exists; choose --output to avoid overwrite');pool=None if a.archive_only else load_pool(a.root);s,rows,methods,budget_rows=audit(archive,pool);out.mkdir(parents=True);write(out/'summary.json',s);csvfile(out/'terminal_obstruction.csv',rows);csvfile(out/'method_metrics.csv',methods);csvfile(out/'budget_obstruction.csv',budget_rows);write(out/'manifest.json',{p.name:sha(p.read_bytes()) for p in out.iterdir() if p.is_file()});print(json.dumps(s,indent=2))
if __name__=='__main__':main()
