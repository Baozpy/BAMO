"""Complete two existing three-image joint cubes and audit sparse reconstruction.

This is within-episode reconstruction, not prospective future-demand prediction.
"""
import argparse
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import requests
import build_mmdu_reward_pilot_v2 as base
import evaluate_mmdu_crossmodal_replication as rep

PROTOCOL = 'mmdu-sparse-joint-cube-v1'
STATES = list(itertools.product((0, 1), repeat=4))
TERMS = [s for d in range(5) for s in itertools.combinations(range(4), d)]
X = np.array([[float(all(x[i] for i in s)) for s in TERMS] for x in STATES])
ANCHORS = [i for i, x in enumerate(STATES) if len(set(x[1:])) == 1]


def prepare(args):
    cfg = base.load(args.replication/'config.json')
    old_cfg = base.load(args.baseline/'config.json')
    if cfg['protocol'] != rep.PROTOCOL or cfg['baseline_sha256'] != base.sha((args.baseline/'config.json').read_bytes()):
        raise ValueError('Replication provenance mismatch')
    sizes = list(dict.fromkeys(len(m['images']) for m in cfg['manifest']))
    counts = [sum(len(m['images']) == n for m in cfg['manifest']) for n in sizes]
    nq = {len(m['query_turns']) for m in cfg['manifest']}
    if len(set(counts)) != 1 or len(nq) != 1:
        raise ValueError('Nonuniform replication configuration')
    old_args = SimpleNamespace(audit=args.audit, images=args.images, sizes=sizes,
                               per_size=counts[0], queries=nq.pop(), selection_seed=cfg['selection_seed'])
    old, manifest, source = rep.prepare(old_args, old_cfg)
    if manifest != cfg['manifest'] or source != cfg['source'] or [c['case_id'] for c in old] != cfg['order'] or {c['case_id']:c['prompt_sha256'] for c in old} != cfg['prompt_hashes']:
        raise ValueError('Could not reconstruct exact replication cases')
    keys = ('model','model_digest','seed','context','max_tokens','temperature','think','modes','jpeg_quality')
    if any(cfg[k] != old_cfg[k] for k in keys):
        raise ValueError('Decoding protocol mismatch')
    journal = args.replication/'predictions.jsonl'
    old_done = base.read_journal(journal, old)
    if len(old_done) != len(old):
        raise ValueError('Replication must be complete')
    chosen = [m for m in manifest if len(m['images']) == 3]
    obs = {o['episode_id']:o for o in base.load(args.audit/'observations.json')}
    future = {o['episode_id']:{q['turn']:q for q in o['queries']} for o in base.load(args.audit/'future_queries.json')}
    index = base.index_images(args.images)
    lookup = {(c['episode_id'],c['turn'],c['condition'],c['allocation']):c for c in old}
    cases, new, reused, costs = [], [], {}, []
    for m in chosen:
        eid=m['episode_id']; o=obs[eid]; reps,meta=base.prepare_images(o,index)
        if meta != m['images']: raise ValueError('Image manifest mismatch')
        full=base.history_text(o)
        short='\n\n'.join(f"Turn {r['turn']}\nUser: {r['question']}" for r in o['history'])
        before=f'Historical dialogue (ends at the memory decision point):\n{full}\n\nCurrent question:'
        after=f'Historical dialogue (ends at the memory decision point):\n{short}\n\nCurrent question:'
        text_bytes=len(full.encode())-len(short.encode())
        costs.append(dict(episode_id=eid,text_increment_bytes=text_bytes,low_bytes=[len(r['L']) for r in reps],question_only_bytes=len(short.encode())))
        for turn in m['query_turns']:
            q=future[eid][turn]
            for state in STATES:
                cond='full' if state[0] else 'question_only'
                alloc=''.join('L' if x else 'D' for x in state[1:])
                p=base.prompt(o,q['question'],alloc)
                if p.count(before)!=1: raise ValueError('Invalid history boundary')
                if not state[0]: p=p.replace(before,after,1)
                images=[r[a] for r,a in zip(reps,alloc) if a!='D']
                k=(eid,turn,cond,alloc)
                if k in lookup:
                    c=lookup[k]
                    if c['prompt']!=p or c['images']!=images: raise ValueError('Reused input mismatch')
                    reused[c['case_id']]=old_done[c['case_id']]
                else:
                    cid=base.sha(json.dumps([PROTOCOL,*k]).encode())[:24]
                    c=dict(case_id=cid,episode_id=eid,turn=turn,condition=cond,allocation=alloc,
                           memory_bytes=sum(map(len,images)),prompt=p,prompt_sha256=base.sha(p.encode()),images=images,
                           question=q['question'],reference=q['answer'],history=full)
                    new.append(c)
                cases.append(c)
    if not chosen or len({c['case_id'] for c in cases})!=len(cases): raise ValueError('Invalid cube selection')
    random.Random(args.seed).shuffle(new)
    config=dict(protocol=PROTOCOL,source=source,replication_config_sha256=base.sha((args.replication/'config.json').read_bytes()),
                replication_journal_sha256=base.sha(journal.read_bytes()),manifest=chosen,costs=costs,
                selection_seed=args.seed,order=[c['case_id'] for c in new],reused=sorted(reused),
                prompt_hashes={c['case_id']:c['prompt_sha256'] for c in cases},**{k:cfg[k] for k in keys})
    return cases,new,reused,config


def export(output,cases,done,seed):
    review=[]; mapping=[]
    for c in cases:
        rid=base.sha(f"{PROTOCOL}:{seed}:{c['case_id']}".encode())[:24]
        review.append(dict(review_id=rid,episode_id=c['episode_id'],turn=c['turn'],question=c['question'],history=c['history'],reference_answer=c['reference'],candidate_answer=done[c['case_id']]['answer'],score='',query_eligible='',notes=''))
        mapping.append({**{k:c[k] for k in ('case_id','episode_id','turn','condition','allocation','memory_bytes')},'review_id':rid})
    random.Random(seed+81).shuffle(review)
    path=output/'review_blind.csv'
    if path.exists():
        fields=[k for k in review[0] if k not in ('score','query_eligible','notes')]
        core=lambda rs:{r['review_id']:tuple(str(r[k]) for k in fields) for r in rs}
        if core(rep.read_csv(path))!=core(review): raise ValueError('Existing blind review differs')
    else: base.write_csv(path,review)
    base.write_csv(output/'review_mapping.csv',mapping)
    base.write_csv(output/'predictions.csv',[dict(done[c['case_id']],condition=c['condition']) for c in cases])


def load_cubes(output,review):
    def index(path):
        rows=rep.read_csv(path); d={r['review_id']:r for r in rows}
        if len(d)!=len(rows): raise ValueError('Duplicate review IDs')
        return d
    b,r,m=map(index,(output/'review_blind.csv',review,output/'review_mapping.csv'))
    if set(b)!=set(r) or set(b)!=set(m): raise ValueError('Review IDs differ')
    groups={}
    for rid,row in r.items():
        if any(row[k]!=b[rid][k] for k in ('episode_id','turn','question','history','reference_answer','candidate_answer')): raise ValueError('Review content changed')
        p=m[rid]; key=(row['episode_id'],row['turn'])
        if key!=(p['episode_id'],p['turn']): raise ValueError('Mapping mismatch')
        flag=row['query_eligible']; a=p['allocation']; cond=p['condition']
        if flag not in ('0','1') or len(a)!=3 or set(a)-set('DL') or cond not in rep.CONDITIONS: raise ValueError('Invalid review row')
        x=(int(cond=='full'),*(int(v=='L') for v in a)); i=STATES.index(x)
        g=groups.setdefault(key,(flag,{}))
        if g[0]!=flag or i in g[1]: raise ValueError('Inconsistent eligibility or duplicated allocation')
        y=float(row['score']) if flag=='1' else None
        if flag=='1' and y not in (0,.5,1): raise ValueError('Invalid score')
        g[1][i]=y
    ep=defaultdict(list)
    for (eid,turn),(flag,scores) in groups.items():
        if len(scores)!=16: raise ValueError('Incomplete cube')
        if flag=='1': ep[eid].append(np.array([scores[i] for i in range(16)]))
    return ep


def fit(idx,y,method):
    degree={'additive':1,'pairwise':2,'full_ridge':4,'sparse_joint':4}[method]
    cols=[j for j,s in enumerate(TERMS) if len(s)<=degree]
    a=X[np.ix_(idx,cols)]; b=y[idx]; w=np.array([0. if not TERMS[j] else float(len(TERMS[j])) for j in cols])
    # All constants fixed before evaluation; no held-out labels enter fitting.
    if method!='sparse_joint':
        beta=np.linalg.solve(a.T@a/len(idx)+.01*np.diag(w),a.T@b/len(idx))
    else:
        # Convex weighted L1 objective, with a small L2 term for stability.
        # FISTA with a Lipschitz step and no intercept penalty.
        lam=.005; l2=.001
        lip=np.linalg.norm(a,2)**2/len(idx)+l2*max(w)
        beta=np.zeros(len(cols)); z=beta.copy(); t=1.
        for _ in range(1500):
            v=z-((a.T@(a@z-b))/len(idx)+l2*w*z)/lip
            nxt=np.sign(v)*np.maximum(abs(v)-lam*w/lip,0)
            nt=(1+np.sqrt(1+4*t*t))/2
            z=nxt+(t-1)/nt*(nxt-beta)
            if np.max(abs(nxt-beta))<1e-9: beta=nxt; break
            beta=nxt; t=nt
    pred=np.clip(X[:,cols]@beta,0,1)
    return pred,int(np.count_nonzero(abs(beta[1:])>1e-6))


def choose(y,cost,budget):
    return max((i for i,c in enumerate(cost) if c<=budget),key=lambda i:(float(y[i]),-int(cost[i]),-i))


def analyze(ep,costs,output,labels=(8,12),trials=32,seed=8026):
    rows=[]; contrasts=[]
    for eid,ys in sorted(ep.items()):
        y=np.mean(ys,axis=0); c=costs[eid]
        cost=np.array([x[0]*c['text_increment_bytes']+sum(a*b for a,b in zip(x[1:],c['low_bytes'])) for x in STATES])
        contrasts.append(dict(episode_id=eid,queries=len(ys),fourth=float(sum((-1)**(4-sum(x))*v for x,v in zip(STATES,y))),utility_min=float(y.min()),utility_max=float(y.max())))
        for trial in range(trials):
            rem=[i for i in range(16) if i not in ANCHORS]
            random.Random(seed+trial).shuffle(rem)
            for l in labels:
                idx=sorted(ANCHORS+rem[:l-len(ANCHORS)]); test=[i for i in range(16) if i not in idx]
                for method in ('additive','pairwise','full_ridge','sparse_joint'):
                    pred,nz=fit(idx,y,method)
                    err=pred[test]-y[test]
                    # Observed utilities are available to all policies; predictions fill only unknown states.
                    decision=pred.copy(); decision[idx]=y[idx]
                    regrets=[]; unseen=[]
                    for f in (.25,.5,.75):
                        budget=int(cost.max()*f); a=choose(decision,cost,budget); oracle=choose(y,cost,budget)
                        regrets.append(float(y[oracle]-y[a])); unseen.append(int(a not in idx))
                    rows.append(dict(episode_id=eid,trial=trial,labels=l,method=method,mse=float(np.mean(err**2)),regret=mean(regrets),nonzero=nz,unseen_choice=mean(unseen)))
    if not rows: raise ValueError('No eligible complete episodes')
    base.write_csv(output/'reconstruction_cases.csv',rows); base.write_csv(output/'cube_contrasts.csv',contrasts)
    summary=[]
    for l in labels:
        for method in ('additive','pairwise','full_ridge','sparse_joint'):
            rr=[r for r in rows if r['labels']==l and r['method']==method]
            summary.append(dict(labels=l,method=method,episodes=len(ep),**{k:mean(r[k] for r in rr) for k in ('mse','regret','nonzero','unseen_choice')}))
    base.write_csv(output/'reconstruction_summary.csv',summary)
    print('SPARSE JOINT RECONSTRUCTION (within-episode, descriptive)')
    for r in summary: print(f"L={r['labels']:2d} {r['method']:13s} MSE={r['mse']:.6f} Regret={r['regret']:.6f} Nonzero={r['nonzero']:.2f} UnseenChoice={r['unseen_choice']:.3f}")
    for r in contrasts: print(r)
    print('Repeated masks are not independent episodes; reward bank is retrospective.')


def self_test():
    import tempfile
    assert len(STATES)==len(TERMS)==16 and len(ANCHORS)==4
    y=X[:,0]*.1+X[:,1]*.4+X[:,5]*.3
    for method in ('additive','pairwise','full_ridge','sparse_joint'):
        p,n=fit(list(range(16)),y,method); assert p.shape==(16,) and np.all((p>=0)&(p<=1))
    # A held-out label must not change fitted predictions.
    idx=list(range(8)); yy=y.copy(); yy[8:]=1-yy[8:]
    for method in ('additive','pairwise','full_ridge','sparse_joint'):
        assert np.array_equal(fit(idx,y,method)[0],fit(idx,yy,method)[0])
    assert abs(sum((-1)**(4-sum(x))*v for x,v in zip(STATES,X[:,-1]))-1)<1e-10
    with tempfile.TemporaryDirectory() as d:
        analyze({'e':[y]},{'e':dict(text_increment_bytes=100,low_bytes=[20,30,40])},Path(d),trials=2)
        assert (Path(d)/'reconstruction_summary.csv').exists()
    print('Self-test passed: cube basis, held-out label isolation, bounded predictions, budget decisions.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',type=Path,default=Path('data/mmdu/audit')); p.add_argument('--images',type=Path,default=Path('data/mmdu/mmdu_pics'))
    p.add_argument('--baseline',type=Path,default=Path('results/mmdu_reward/pilot_concise')); p.add_argument('--replication',type=Path,default=Path('results/mmdu_reward/crossmodal_replication'))
    p.add_argument('--output',type=Path,default=Path('results/mmdu_reward/sparse_joint')); p.add_argument('--url',default='http://localhost:11434'); p.add_argument('--seed',type=int,default=8026)
    p.add_argument('--plan',action='store_true'); p.add_argument('--self-test',action='store_true'); p.add_argument('--summarize',action='store_true'); p.add_argument('--review',type=Path)
    args=p.parse_args()
    if args.self_test: self_test(); return
    if args.summarize:
        if args.review is None: p.error('--review required')
        cfg=base.load(args.output/'config.json'); ep=load_cubes(args.output,args.review)
        analyze(ep,{str(c['episode_id']):c for c in cfg['costs']},args.output); return
    cases,new,reused,cfg=prepare(args)
    print(f'JOINT CUBE | episodes={len(cfg["manifest"])} queries={sum(len(m["query_turns"]) for m in cfg["manifest"])} reused={len(reused)} new={len(new)} total={len(cases)}')
    for m in cfg['manifest']: print(f"episode={m['episode_id']} turns={m['query_turns']}")
    if args.plan: print('Plan only: no Ollama calls or output files.'); return
    run=SimpleNamespace(url=args.url,**{k:cfg[k] for k in ('model','seed','context','max_tokens')})
    with requests.Session() as session:
        if base.get_model(session,run)!=cfg['model_digest']: raise ValueError('Model digest mismatch')
        args.output.mkdir(parents=True,exist_ok=True); cp=args.output/'config.json'
        if cp.exists():
            if base.load(cp)!=cfg: raise ValueError('Config changed; use a new output directory')
        else:
            if any(args.output.iterdir()): raise ValueError('Nonempty output without config')
            base.write_json(cp,cfg)
        journal=args.output/'predictions.jsonl'; done=base.read_journal(journal,new)
        print(f'Resumed={len(done)}')
        for i,c in enumerate(new,1):
            if c['case_id'] in done: continue
            r=base.call(session,run,c)
            with journal.open('a',encoding='utf-8') as f: f.write(json.dumps(r,ensure_ascii=False)+'\n'); f.flush()
            done[c['case_id']]=r
            print(f"{i}/{len(new)} episode={c['episode_id']} turn={c['turn']} {c['condition']} {c['allocation']} tokens={r['generated_tokens']} seconds={r['seconds']:.2f}",flush=True)
        export(args.output,cases,{**reused,**done},args.seed)
        print(f'New answers={len(done)}/{len(new)}; combined review={len(cases)}')
        print(f'Blind review: {args.output/"review_blind.csv"}')


if __name__=='__main__': main()
