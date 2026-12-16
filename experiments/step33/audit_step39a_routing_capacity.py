#!/usr/bin/env python3
"""Step39A. Metadata-only feasibility of a new write-budget comparison.
Run 'self-test' or 'audit' from BAMO. Python 3.9+, standard library only.
No model or dataset client is imported. No new split or routing policy is locked.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from math import comb, prod
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

BASE = Path('results/step33')
OUT = BASE/'yanami_step39a_routing_capacity_v1'
CONTEXT = 'yanami_context_plan_v1'
COHORT = 'yanami_cohort_lock_v1'
PREFLIGHT = 'yanami_context_preflight_lock_v1'
PREVIOUS = 'yanami_step38c_routing_null_v1'
PINS = {
    CONTEXT:'590fec312bcb8bfb1f1489743ce6161b765fcee38946ce80453a657b04eae5a8',
    COHORT:'6a8b3e90eab0d0fb506cc8d18088ebe1f88daaab0c7dd12b31644b8b627a2c7a',
    PREVIOUS:'e6ec68b5e233bee1c60d7344c5deceb96ccdb1cc7b40fe6cae06b2f8c676b661',
}
ORDER_SEED = 2026121301
PLAN = {
    'stage':'Planning only. No allocation, score, split or inference authorization.',
    'scope':'Replay the original representative selection. Exclude every component in the 120-request Step33 plan, including unused slots. Verify coverage of all 100 prior cohort components.',
    'candidate_unit':'One representative per remaining Step33 exact-overlap component. No claim of semantic independence, absence of other exposures, runtime fit or QA validity.',
    'design':'Illustrative 40 percent dialogue quota based on the Step38B selection fraction. Group by scenario and historical image count. Use largest remainders with lexicographic tie breaks. No component is assigned S.',
    'control':'A future score and a uniform random subset would get the same quota in every stratum. This matches dialogue and image-write slots exactly. Stored sketch bytes, elapsed time and token count can differ.',
    'resources':'Planning ceilings for full D and S panel, one write per image, four questions per component per endpoint, at most one generation and one judgment per slot. Excludes context checks, smoke tests and router overhead. This is separate from deployment writes.',
    'illustration':'Unstratified fixed-count upper tail only. Round 7/40 and 4/40 to the nearest counts, halves upward. Assume all other gains zero. This is not prospective power or a threshold for the stratified study.',
    'verification':'Checks hashes of consumed members and original planned identities. No image decoding, prior model journal replay or comprehensive exposure certification.'
}

def need(c,msg):
    if not c:
        raise ValueError(msg)

def pack(v):
    return json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()

def sha(data):
    return sha256(data).hexdigest()

def plain(p,expected):
    need(p.is_file() and not p.is_symlink(), 'Missing or unsafe file '+str(p))
    data=p.read_bytes()
    need(sha(data)==expected, 'Content mismatch '+str(p))
    return json.loads(data)

def load(root,folder,pin,*names):
    d=root/BASE/folder
    need(d.is_dir() and not d.is_symlink(), 'Missing or unsafe directory '+str(d))
    table=plain(d/'manifest.json',pin)
    return tuple(plain(d/n,table[n]) for n in names)

def key(r):
    return (r['scenario'],r['sample_id'])

def representatives(rows):
    # Same grouping, rank and seeded order as prepare_step33_yanami_cohort.py.
    need(len({key(r) for r in rows})==len(rows),'Duplicate source record')
    groups=defaultdict(list)
    for r in rows:
        if r['offline_cost_eligible']:
            groups[r['component_id']].append(r)
    def rank(r):
        return (sha(pack(['BAMO-STEP33-REP-v1',*key(r)])),*key(r))
    reps=[min(groups[c],key=rank) for c in sorted(groups)]
    Random(ORDER_SEED).shuffle(reps)
    return reps

def residual(rows,requests,splits,attempted):
    need(len(rows)==377 and sum(r['offline_cost_eligible'] for r in rows)==374,'Context row counts')
    reps=representatives(rows)
    need(len(reps)==370 and len(requests)==120,'Expected 370 representatives and 120 plans')
    for i,(a,b) in enumerate(zip(reps,requests),1):
        need(b['index']==i and all(a[k]==b[k] for k in ('scenario','sample_id','component_id','q','C_M',
             'diagnostic_prompt_sha256','diagnostic_attachment_hashes')),'Preflight order or identity mismatch')
    sizes={'development':20,'calibration':40,'test':40}
    need({k:len(v) for k,v in splits.items()}==sizes,'Split sizes')
    old=set()
    for name,group in splits.items():
        for row in group:
            j=row['index']
            need(row['split']==name and 1<=j<=attempted<=120,'Bad split index')
            job=requests[j-1]
            need(all(row[k]==job[k] for k in ('scenario','sample_id','component_id','q','request_sha256')),'Split identity')
            old.add(row['component_id'])
    excluded={r['component_id'] for r in requests}
    pool=reps[len(requests):]
    remaining={r['component_id'] for r in pool}
    need(len(old)==100 and old<=excluded and len(excluded)==120 and len(remaining)==250 and
         remaining.isdisjoint(excluded),'Component partition')
    # Check the whole excluded components, including nonrepresentative histories.
    old_rows=[r for r in rows if r['component_id'] in excluded]
    for field in ('source_history_sha256','history_sha256'):
        need({r[field] for r in pool}.isdisjoint({r[field] for r in old_rows}),'History overlap '+field)
    def attachments(items):
        return {v for r in items for v in r['diagnostic_attachment_hashes']}
    shared=attachments(pool)&attachments(old_rows)
    return pool,len(shared)

def read_inputs(root):
    old,=load(root,PREVIOUS,PINS[PREVIOUS],'summary.json')
    need(old['status']=='step38c_exploratory_routing_null_complete' and
         old['folds_replayed']==40 and old['observed_gain_vs_D']==-2,'Step38C mismatch')
    ctx,rows=load(root,CONTEXT,PINS[CONTEXT],'summary.json','context_plans_private.json')
    need(ctx['offline_cost_eligible_components']==370,'Context summary')
    co,protocol,splits=load(root,COHORT,PINS[COHORT],'summary.json','protocol.json','splits_private.json')
    pin=co['preflight_lock_manifest_sha256']
    need(co['cohort_selected']==100 and pin==protocol['preflight_lock_manifest_sha256'],'Cohort binding')
    spec,requests=load(root,PREFLIGHT,pin,'protocol.json','requests_private.json')
    need(spec['input_manifest_pins'][str(BASE/CONTEXT)]==PINS[CONTEXT] and
         spec['order_seed']==ORDER_SEED and spec['maximum_nonreward_calls']==120,'Preflight binding')
    pool,shared=residual(rows,requests,splits,co['preflight_attempts'])
    return pool,shared,co['preflight_attempts'],dict(PINS,**{PREFLIGHT:pin})

def quotas(counts):
    # 2/5 of all dialogues, then proportional quotas in each stratum.
    total=(2*sum(counts.values())+2)//5
    ks={s:2*n//5 for s,n in counts.items()}
    order=sorted(counts,key=lambda s:(-(2*counts[s]%5),s))
    for s in order[:total-sum(ks.values())]:
        ks[s]+=1
    need(sum(ks.values())==total and all(0<=k<=counts[s] for s,k in ks.items()),'Quota error')
    return ks

def reference(n,k):
    plus,minus=(7*n+20)//40,(4*n+20)//40
    zero=n-plus-minus
    hist=Counter()
    for a in range(plus+1):
        for b in range(minus+1):
            t=k-a-b
            if 0<=t<=zero:
                hist[a-b]+=comb(plus,a)*comb(minus,b)*comb(zero,t)
    denom=comb(n,k)
    need(sum(hist.values())==denom,'Reference enumeration')
    tail=0
    for v in sorted(hist, reverse=True):
        if 20*(tail+hist[v])>denom:
            break
        cutoff=v
        tail+=hist[v]
    if not tail:
        return dict(cutoff=None)
    return dict(assumed_helpful=plus,assumed_harmful=minus,assumed_tied=zero,
                expected_random_gain=k*(plus-minus)/n,always_S_gain=plus-minus,
                min_gain_for_one_sided_5pct=cutoff,tail_at_cutoff=round(tail/denom,9),
                tail_one_below=round((tail+hist[cutoff-1])/denom,9))

def capacity(pool):
    need(all(type(r['q']) is int and 2<=r['q']<=8 for r in pool),'Image counts')
    counts=Counter((r['scenario'],r['q']) for r in pool)
    ks=quotas(counts)
    n=len(pool)
    k=sum(ks.values())
    total=sum(q*size for (_,q),size in counts.items())
    writes=sum(q*t for (_,q),t in ks.items())
    flexible=sum(counts[s] for s,t in ks.items() if 0<t<counts[s])
    details=[dict(scenario=s[0],images=s[1],components=counts[s],S_quota=ks[s],
                  S_image_writes=ks[s]*s[1]) for s in sorted(ks)]
    result=dict(candidate_components=n,by_scenario=dict(sorted(Counter(r['scenario'] for r in pool).items())),
                strata=len(counts),components_with_within_stratum_choice=flexible,
                components_without_choice=n-flexible,matched_subsets=str(prod(comb(counts[s],t) for s,t in ks.items())),
                illustrative_each_policy=dict(S_dialogues=k,D_dialogues=n-k,S_image_writes=writes,
                    saved_image_writes_vs_all_S=total-writes,write_reduction_pct=round(100*(total-writes)/total,4)),
                full_panel_planning_only=dict(all_S_image_writes=total,questions_if_valid=4*n,
                    generation_slots=8*n,judge_slots=8*n,subtotal_excluding_overhead=total+16*n),
                unstratified_scenario_only=reference(n,k))
    return result,details

def seal(root,docs):
    out=root/OUT
    need(not out.is_symlink(),'Unsafe output')
    data={k:pack(v) for k,v in docs.items()}
    data['manifest.json']=pack({k:sha(v) for k,v in data.items()})
    if not out.exists():
        with TemporaryDirectory(dir=out.parent) as tmp:
            stage=Path(tmp)/'new'
            stage.mkdir()
            for k,v in data.items():
                (stage/k).write_bytes(v)
            stage.rename(out)
    need(out.is_dir() and {p.name for p in out.iterdir()}==set(data) and
         all((out/k).is_file() and not (out/k).is_symlink() and (out/k).read_bytes()==v
             for k,v in data.items()),'Different existing result preserved')
    return sha(data['manifest.json'])

def audit(root):
    pool,shared,attempts,pins=read_inputs(root)
    summary,details=capacity(pool)
    summary.update(status='step39a_metadata_capacity_complete' if not shared else 'step39a_encoded_overlap_review_required',
                   source_manifests=pins,script_sha256=sha(Path(__file__).read_bytes()),
                   offline_eligible_components=370,excluded_preflight_plan=120,prior_attempts=attempts,
                   prior_cohort=100,shared_M_attachment_hashes_with_prior_plan=shared,
                   model_calls=0,network_downloads=0,qa_values_read=0,raw_histories_read=0,
                   new_split_locked=False,inference_authorized=False,method_frozen=False,
                   runtime_fit_verified=False,complete_prior_exposure_certified=False,
                   scope='Metadata only. Counts are candidates. Illustrative write matching does not match stored bytes.')
    pin=seal(root,{'summary.json':summary,'strata.json':details,'plan.json':PLAN})
    return dict(summary,audit_manifest_sha256=pin)

def synthetic():
    rows=[]
    for i in range(377):
        cid=i if i<370 else i-370
        rows.append(dict(scenario='fixture'+str(i%4),sample_id=str(i),component_id=str(cid),
            offline_cost_eligible=i<374,q=2+i%7,C_M=2000+i,source_history_sha256='s'+str(i),
            history_sha256='h'+str(i),diagnostic_prompt_sha256=str(i),diagnostic_attachment_hashes=[str(i)]))
    requests=[dict(r,index=i,request_sha256='r'+str(i)) for i,r in enumerate(representatives(rows)[:120],1)]
    splits={s:[dict(r,split=s) for r in requests[a:b]]
            for s,a,b in [('development',0,20),('calibration',20,60),('test',60,100)]}
    return rows,requests,splits

def selftest():
    rows,requests,splits=synthetic()
    pool,repeats=residual(list(reversed(rows)),requests,splits,100)
    a,detail=capacity(pool)
    need(len(pool)==250 and not repeats and a['illustrative_each_policy']['S_dialogues']==100,'Pool')
    need(capacity(pool[::-1])==(a,detail),'Order dependence')
    need(reference(250,100)['min_gain_for_one_sided_5pct']==15,'Illustrative scenario')
    need(reference(40,16)['min_gain_for_one_sided_5pct']==5,'Small scenario')
    ex=[2]*4+[5]*3+[7]*3
    qs=quotas(Counter(('a',i) for i in ex))
    sums=[sum(sub) for sub in combinations(ex,4) if all(sub.count(q)==k for (_,q),k in qs.items())]
    need(len(sums)==54 and len(set(sums))==1,'Unequal matched write counts')
    bad=requests.copy()
    bad[-1]=requests[0]
    try:
        residual(rows,bad,splits,100)
    except ValueError:
        pass
    else:
        raise ValueError('Invalid prior plan accepted')
    with TemporaryDirectory() as d:
        root=Path(d)
        (root/BASE).mkdir(parents=True)
        docs={'summary.json':a,'strata.json':detail}
        need(seal(root,docs)==seal(root,docs),'Replay failed')
    return dict(status='step39a_self_test_passed',synthetic_candidates=250,
                equal_write_subsets_checked=len(sums),prior_plan_guard=True,model_calls=0,qa_values_read=0)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['self-test','audit'])
    p.add_argument('--root',type=Path,default=Path.cwd())
    args=p.parse_args()
    print(json.dumps(selftest() if args.action=='self-test' else audit(args.root.resolve()),indent=2))
