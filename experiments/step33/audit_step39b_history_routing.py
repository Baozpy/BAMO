#!/usr/bin/env python3
"""BAMO Step39B, retrospective history-only screen. Python 3.9+ stdlib.
Run self-test or audit from the BAMO root. No external services or raw QA.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from math import comb, prod
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

BASE = Path('results/step33')
OUT = BASE/'yanami_step39b_history_routing_v1'
PINS = {
    'step39a_routing_capacity':'3daf2906e242b995241c334e34ea90b5785ad3227b5015ddb7a3edb8a74c8444',
    'static_calibration_lock':'ba7b17ff8b326c5866cf0b29c4322e678b89c8c856f693bc52c9772b1825c6f0',
    'history_inventory':'77ce5e28e24a028f0e29f21517cfc2312b1fdfa6fb1e179abedf2f11e0ab2a91',
    'context_plan':'590fec312bcb8bfb1f1489743ce6161b765fcee38946ce80453a657b04eae5a8',
    'step38b_prewrite_routing':'67360f5a740ea6e71ede83c49b99f30a691f246034fed727fb9bd12c6e165596',
    'semantic_sketch_eval_lock':'6c32667881249a65240b9e79cf87250ec146f69bb2872dabfee61e0718e398e9',
}
PLAN = {
    'scope':'Only C001-C040 previously scored. Post hoc exploratory screen. Prior aggregate outcomes and development history structure influenced the design. No tuning, fresh evaluation, or risk certification.',
    'unit':'One batch decision per dialogue for all four questions before sketch writing. No repeat across budgets. Scenario and image count define matching strata.',
    'score':'For round t let m be the number of distinct images first introduced by the user there. Let u count distinct NFKC casefolded alphanumeric words in the two roles of that round absent from all other rounds in this history. Score = sum over m>0 of m*m/(m+u), divided by all distinct images. Higher gets S. Proxy for sparse textual description only.',
    'controls':'Prefer smaller serialized history under the same quotas. Also enumerate uniform subsets within each stratum via integer convolution. All policies share the exact planned image-write count. Storage bytes measured separately after selection.',
    'quota':'Step39A largest remainders by (scenario,q) at two fifths. Ties by sorted stratum. Within each policy break equal scores with a fixed hash of the source history. Report the entire score-tie gain range.',
    'diagnostic':'Tail fraction = fraction of matched random policies reaching at least this gain on fixed observed outcomes. No population inference or adaptation. Oracle uses labels for descriptive headroom only. No 15-question cutoff.',
    'sources':'Verify each consumed member. Scan sealed history inventory bytes for 40 bound hashes. Decode just their records. Read original paired gains and recorded S costs only after both selections. No raw QA, sketches, pixels or generated answers.',
}
def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def pack(v):
    return json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()

def sha(data):
    return sha256(data).hexdigest()

def checked(path,pin):
    check(path.is_file() and not path.is_symlink(),'Missing or unsafe file '+str(path))
    raw=path.read_bytes()
    check(sha(raw)==pin,'SHA256 mismatch '+str(path))
    return raw

def source(root,stage,name,raw=False):
    folder=root/BASE/('yanami_'+stage+'_v1')
    check(folder.is_dir() and not folder.is_symlink(),'Unsafe directory '+str(folder))
    table=json.loads(checked(folder/'manifest.json',PINS[stage]))
    data=checked(folder/name,table[name])
    return data if raw else json.loads(data)

def extract(data,wanted,total):
    # In the pinned canonical Step33 array, dialogue_rounds is the first
    # sorted key of each top-level history. Quoted text is JSON-escaped.
    check(data.startswith(b'[{"dialogue_rounds":') and data.endswith(b'}]'),'History serialization')
    offsets=[m.start()+1 for m in re.finditer(rb'(?:\[|,)\{"dialogue_rounds":',data)]
    check(len(offsets)==total and offsets[0]==1,'History boundaries')
    found={}
    for a,b in zip(offsets,offsets[1:]+[len(data)]):
        part=data[a:b-1]
        hit=re.search(rb'"history_sha256":"([a-f0-9]{64})"',part)
        check(hit is not None,'Missing history hash')
        h=hit[1].decode()
        if h not in wanted:
            continue
        record=json.loads(part)
        check(h not in found and record['history_sha256']==h==sha(pack(record['turns'])),'History identity')
        found[h]=record
    check(set(found)==wanted,'Insufficient history coverage')
    return found

def sparse_score(turns,q):
    seen=set()
    tokens=defaultdict(set)
    first=Counter()
    check(len(turns)>0 and len(turns)%2==0,'Role pairs')
    for j,row in enumerate(turns):
        t=j//2
        check(row['turn']==t and row['role']==('user','assistant')[j%2],'History order')
        for part in row['parts']:
            if part['type']=='text':
                txt=unicodedata.normalize('NFKC',part['text']).casefold()
                tokens[t].update(re.findall(r'[^\W_]+',txt))
            else:
                check(part['type']=='image','Part type')
                tag=part['path']
                if tag not in seen and row['role']=='user':
                    first[t]+=1
                seen.add(tag)
    check(len(seen)==q and q>0,'Image count')
    freq=Counter(w for words in tokens.values() for w in words)
    total=F(0)
    for t,m in first.items():
        u=sum(freq[w]==1 for w in tokens[t])
        total+=F(m*m,m+u)
    return total/q

def features(root):
    old=source(root,'step39a_routing_capacity','summary.json')
    check(old['status']=='step39a_metadata_capacity_complete' and old['candidate_components']==250
          and old['shared_M_attachment_hashes_with_prior_plan']==0,'39A binding')
    ids=source(root,'static_calibration_lock','binding_private.json')
    check(set(ids)=={f'C{i:03d}' for i in range(1,41)} and len({r['component_id'] for r in ids.values()})==40,'40 historical components')
    plans=source(root,'context_plan','context_plans_private.json')
    by={(r['scenario'],r['sample_id']):r for r in plans}
    check(len(by)==len(plans)==377,'Plan coverage')
    bound={}
    for e,x in sorted(ids.items()):
        p=by[x['scenario'],x['sample_id']]
        check(x['episode']==e and x['component_id']==p['component_id'] and p['offline_cost_eligible'],'Static binding')
        bound[e]=p
    wanted={p['source_history_sha256'] for p in bound.values()}
    check(len(wanted)==40,'Duplicate bound history')
    records=extract(source(root,'history_inventory','histories_private.json',True),wanted,400)
    out={}
    for e,p in bound.items():
        h=p['source_history_sha256']
        r=records[h]
        check(all(r[k]==p[k] for k in ('scenario','sample_id','history_image_paths')),'History to plan binding')
        q=p['q']
        check(2<=q<=8 and r['unique_history_images']==q,'History image metadata')
        out[e]=dict(stratum=(p['scenario'],q),cost=p['history_bytes'],
                    score=sparse_score(r['turns'],q),tie=sha(pack(['step39b-v1',h])))
    check(sum(x['cost'] for x in out.values())==126618 and sum(x['stratum'][1] for x in out.values())==183,'Step35 input totals')
    return out

def group_quota(xs):
    groups=defaultdict(list)
    for e,x in sorted(xs.items()):
        groups[x['stratum']].append(e)
    k={s:2*len(g)//5 for s,g in groups.items()}
    count=(2*len(xs)+2)//5
    order=sorted(groups,key=lambda s:(-(2*len(groups[s])%5),s))
    for s in order[:count-sum(k.values())]:
        k[s]+=1
    check(sum(k.values())==count,'Quota total')
    return groups,k

def choose(xs,groups,k,short=False):
    selected=set()
    borders=[]
    def value(e):
        return -xs[e]['cost'] if short else xs[e]['score']
    for s,g in sorted(groups.items()):
        order=sorted(g,key=lambda e:(-value(e),xs[e]['tie']))
        n=k[s]
        selected.update(order[:n])
        if 0<n<len(g) and value(order[n-1])==value(order[n]):
            tied=[e for e in order if value(e)==value(order[n])]
            borders.append((tied,len(selected.intersection(tied))))
    check(all(len(selected.intersection(g))==k[s] for s,g in groups.items()),'Unmatched strata')
    return selected,borders

def prepare(xs):
    groups,k=group_quota(xs)
    policies={'sparse_text':choose(xs,groups,k),'short_history':choose(xs,groups,k,True)}
    receipt={e:dict(stratum=list(x['stratum']),D_bytes=x['cost'],sparse_score=str(x['score']),
                     **{p:('S' if e in sel else 'D') for p,(sel,_) in policies.items()})
             for e,x in sorted(xs.items())}
    return groups,k,policies,receipt

def outcomes(root,xs):
    folds=source(root,'step38b_prewrite_routing','folds_private.json')
    dec=source(root,'semantic_sketch_eval_lock','decisions_private.json')
    check(len(folds)==len(xs)==len({f['episode'] for f in folds}),'Gain scope')
    check(len(dec)==120 and {(r['episode'],r['budget_index']) for r in dec}==set(product(xs,(1,2,3))),'Cost scope')
    gains={}
    costs={}
    for f in folds:
        e=f['episode']
        check(f['features']==[xs[e]['stratum'][1],xs[e]['cost']],'Fold inputs changed')
        gains[e]=f['observed_delta']
    for r in dec:
        e=r['episode']
        c=r['sketch_bytes']
        check(r['all_D_bytes']==xs[e]['cost'] and r['all_D']=='D'*xs[e]['stratum'][1]
              and r['sketch_feasible'] and c>r['all_D_bytes'] and costs.setdefault(e,c)==c,'D/S cost mismatch')
    check(Counter(gains.values())=={1:7,0:29,-1:4} and sum(costs.values())==189732,'Outcome totals')
    return gains,costs

def subset_hist(values,k):
    # Exact subset sums. Works for gains beyond -1..1 as well.
    tab=[Counter() for _ in range(k+1)]
    tab[0][0]=1
    for i,y in enumerate(values,1):
        for j in range(min(k,i),0,-1):
            for v,c in tab[j-1].items():
                tab[j][v+y]+=c
    check(sum(tab[k].values())==comb(len(values),k),'Subset count')
    return tab[k]

def null(groups,k,y):
    h=Counter({0:1})
    for s,g in sorted(groups.items()):
        one=subset_hist([y[e] for e in g],k[s])
        nxt=Counter()
        for u,a in h.items():
            for v,b in one.items():
                nxt[u+v]+=a*b
        h=nxt
    check(sum(h.values())==prod(comb(len(g),k[s]) for s,g in groups.items()),'Convolution count')
    return h

def number(x):
    return round(float(x),8)

def evaluate(xs,prepared,y,costs):
    groups,k,policies,receipt=prepared
    check(set(xs)==set(y)==set(costs),'Endpoint coverage')
    h=null(groups,k,y)
    count=sum(h.values())
    mean=F(sum(a*b for a,b in h.items()),count)
    mu={e:F(k[s],len(g)) for s,g in groups.items() for e in g}
    check(mean==sum(mu[e]*v for e,v in y.items()),'Expectation mismatch')
    extra={e:costs[e]-x['cost'] for e,x in xs.items()}
    D=sum(x['cost'] for x in xs.values())
    writes=sum(s[1]*k[s] for s in groups)
    def report(sel,borders):
        gain=sum(y[e] for e in sel)
        lo=hi=gain
        for tied,n in borders:
            vs=sorted(y[e] for e in tied)
            actual=sum(y[e] for e in tied if e in sel)
            lo+=sum(vs[:n])-actual
            hi+=sum(vs[-n:])-actual
        check(lo<=gain<=hi and writes==sum(xs[e]['stratum'][1] for e in sel),'Policy accounting')
        total=D+sum(extra[e] for e in sel)
        return dict(correct=151+gain,gain_vs_D=gain,helpful_selected=sum(y[e]>0 for e in sel),
                    harmful_selected=sum(y[e]<0 for e in sel),missed_helpful=sum(y[e]>0 for e in xs if e not in sel),
                    total_bytes=total,saved_bytes_vs_all_S_pct=number(100*(1-F(total,sum(costs.values())))),
                    gain_minus_random=number(gain-mean),
                    fraction_random_at_least_as_good=number(F(sum(c for a,c in h.items() if a>=gain),count)),
                    boundary_tie_components=sum(len(t) for t,n in borders),gain_range_over_ties=[lo,hi])
    a,b=(policies[m][0] for m in ('sparse_text','short_history'))
    out=dict(components=len(xs),questions=160,always_D_correct=151,always_S_correct=154,
             strata=len(groups),movable_components=sum(len(g) for s,g in groups.items() if 0<k[s]<len(g)),
             movable_nonzero_gains=sum(y[e]!=0 for e in xs if 0<mu[e]<1),
             matched_S_dialogues=sum(k.values()),matched_S_image_writes=writes,all_S_image_writes=183,
             matched_random=dict(subsets=count,expected_gain_vs_D=number(mean),expected_correct=number(151+mean),
                  expected_total_bytes=number(D+sum(mu[e]*extra[e] for e in xs)),best_possible_correct=151+max(h),
                  worst_possible_correct=151+min(h)),
             different_dialogue_choices=len(a^b),gain_difference_vs_short=sum(y[e]*((e in a)-(e in b)) for e in xs))
    for p,choice in policies.items():
        out[p]=report(*choice)
    details=[dict(scenario=s[0],q=s[1],size=len(g),quota=k[s],distinct_scores=len({xs[e]['score'] for e in g}),
                  gain_vs_D=sum(y[e] for e in g if e in a),random_gain=number(sum(mu[e]*y[e] for e in g)),
                  available_positive=sum(y[e]>0 for e in g),available_negative=sum(y[e]<0 for e in g))
             for s,g in sorted(groups.items())]
    return out,dict(strata=details,matched_gain_histogram=sorted(h.items()))

def seal(root,docs):
    dest=root/OUT
    check(not dest.is_symlink(),'Unsafe destination')
    data={k:pack(v) for k,v in docs.items()}
    data['manifest.json']=pack({k:sha(v) for k,v in data.items()})
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as d:
            tmp=Path(d)/'new'
            tmp.mkdir()
            for k,v in data.items():
                (tmp/k).write_bytes(v)
            tmp.rename(dest)
    check(dest.is_dir() and {p.name for p in dest.iterdir()}==set(data)
          and all(not (dest/k).is_symlink() and (dest/k).is_file() and (dest/k).read_bytes()==v for k,v in data.items()),
          'Different existing results preserved')
    return sha(data['manifest.json'])

def audit(root):
    xs=features(root)
    prepared=prepare(xs)
    receipt=prepared[-1]
    selection_hash=sha(pack(receipt))
    y,costs=outcomes(root,xs)
    report,detail=evaluate(xs,prepared,y,costs)
    check(sha(pack(receipt))==selection_hash,'Selection changed')
    report.update(status='step39b_history_routing_exploratory_complete',source_manifests=PINS,
                  selection_sha256=selection_hash,script_sha256=sha(Path(__file__).read_bytes()),
                  unicode_version=unicodedata.unidata_version,decoded_historical_dialogues=len(xs),
                  raw_qa_values_read=0,new_pool_histories_decoded=0,test_qa_values_read=0,model_calls=0,
                  network_downloads=0,inference_authorized=False,method_frozen_for_test=False,
                  scope='Post hoc. Exact matched random policy comparison on old outcomes. No independent test claim.')
    pin=seal(root,{'summary.json':report,'plan.json':PLAN,'choices_private.json':receipt,'diagnostic.json':detail})
    return dict(report,audit_manifest_sha256=pin)

def selftest():
    def image(i):
        return dict(type='image',path=str(i))
    def text(t):
        return dict(type='text',text=t)
    def row(t,role,parts):
        return dict(turn=t,role=role,parts=parts)
    turns=[row(0,'user',[image(1),image(1),text('Same CAT cat')]),row(0,'assistant',[text('cat')]),
           row(1,'user',[image(1),text('same')]),row(1,'assistant',[image(2)])]
    check(sparse_score(turns,2)==F(1,4),'Repeated aliases and terms')
    turns[0]['parts'].append(text('blue'))
    check(sparse_score(turns,2)==F(1,6),'Direction')
    h=sha(pack(turns))
    rec=dict(dialogue_rounds=2,turns=turns,history_sha256=h)
    other=dict(dialogue_rounds=1,history_sha256='a'*64,other='escaped },{"dialogue_rounds": and 中文')
    check(extract(pack([other,rec,other]),{h},3)=={h:rec},'Selective decoding')
    groups={('a',2):list(range(5)),('b',3):list(range(5,9)),('c',5):[9]}
    k=dict(zip(groups,[2,2,0]))
    y=dict(enumerate([1,-1,0,0,1,1,0,-1,0,1]))
    exact=Counter(sum(y[i] for c in choice for i in c) for choice in product(*(combinations(g,k[s]) for s,g in groups.items())))
    check(null(groups,k,y)==exact,'Exact random distribution')
    xs={i:dict(stratum=(str(i%4),2+i%3),score=F(i%2),tie=sha(pack(i)),cost=100+i) for i in range(40)}
    gains={i:int(i<7)-int(7<=i<11) for i in xs}
    costs={i:200+i for i in xs}
    pre=prepare(xs)
    out,_=evaluate(xs,pre,gains,costs)
    check(out['matched_S_dialogues']==16 and pre[-1]==prepare(dict(reversed(list(xs.items()))))[-1],'Invariance')
    pre_hash=sha(pack(pre[-1]))
    evaluate(xs,pre,{i:-v for i,v in gains.items()},costs)
    check(pre_hash==sha(pack(pre[-1])),'Label isolation')
    flat={i:dict(x,score=F(0)) for i,x in xs.items()}
    out,_=evaluate(flat,prepare(flat),gains,costs)
    r=out['matched_random']
    check(out['sparse_text']['gain_range_over_ties']==[r['worst_possible_correct']-151,r['best_possible_correct']-151],'Tie bounds')
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/BASE).mkdir(parents=True)
        docs={'summary.json':out}
        check(seal(root,docs)==seal(root,docs),'Replay')
    return dict(status='step39b_self_test_passed',exact_matched_subsets_checked=sum(exact.values()),
                label_isolation=True,tie_bounds=True,selective_history_decode=True,model_calls=0,raw_qa_values_read=0)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['self-test','audit'])
    p.add_argument('--root',type=Path,default=Path.cwd())
    args=p.parse_args()
    print(json.dumps(selftest() if args.action=='self-test' else audit(args.root.resolve()),indent=2))
