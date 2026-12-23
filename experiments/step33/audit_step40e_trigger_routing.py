#!/usr/bin/env python3
"""Step40E. Exact retrospective routing comparisons and Step40D score replay.
Only reads pinned metadata, scores and request hashes. No inference or raw QA.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
from math import comb, prod
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import argparse
import json

BASE=Path('results/step33')
OUT=BASE/'yanami_step40e_trigger_routing_v1'
PINS={
    'step40c_joint_uploads':'c1ab9f405e5bd6126ce251fc9400baca358267d19f28f8c16019bc56435f859e',
    'step40d_joint_upload_qa_lock':'9b51a84bf9ae32e3a1b5903889afcec2c149f5a7875bfbd61be9cd79df53d819',
    'step40d_joint_upload_qa_run':'0ace5a81f761d72b7c120a5e60abd43ada83db1e35c1e7dab0c88642ed56b87b',
    'static_calibration_run':'4d133694063420eb28771198fdc1f2aac02662105a6a5fd5d3d3508316fbdb54',
    'semantic_sketch_eval_run':'e12d29cc177e4ed5ceb77313770e3cda3b4da0bd66a8a7f526f5140ff8e287b6'}
RUNNER='b7d85b6d0e696011e4a01d71a1868b98eb8e23c9cc1d0d0405cd173a03f6ad62'
PROTOCOL={
    'scope':'Exploratory on reused data. Primary descriptive panel excludes two discovery components. No policy search, new sample, label updates, risk guarantee or confirmatory test.',
    'gate':'trigger_full selects S on every component with a Step40C joint upload, D elsewhere. Only D/S outcomes enter random-policy calculations.',
    'matching':'Uniform subsets fixing the observed number selected within each (scenario, distinct history image count) stratum. Exactly matches dialogues, scenario mix and image writes. Byte sensitivity additionally restricts total Step35 storage to at most trigger_full.',
    'comparison':'Fraction reaching or exceeding observed net correct vs D, including the observed gate and ties. Conditional policy ranks on fixed outcomes, not population p-values.',
    'guard':'Step39C partial relabel bounds from Step40C. The same unknown gain is used in both policies. Extremes use upper selected and lower unselected values, or the reverse. They are sensitivity bounds, not confidence intervals.',
    'ties':'Exact judge input hash equality at fixed episode/question implies identical submitted candidate string. Different hashes do not establish distinct semantic meaning.',
    'validation':'Recompute Step40D summary statistics from pinned consumed members. No generation, original prompts, judge journal or raw response replay.'}

def check(c,msg):
    if not c:raise ValueError(msg)
def pack(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
def sha(b):return sha256(b).hexdigest()
def checked(path,pin):
    check(path.is_file() and not path.is_symlink(),'Missing or unsafe '+str(path))
    data=path.read_bytes()
    check(sha(data)==pin,'Changed file '+str(path))
    return data
def reader(root,key):
    folder=root/BASE/('yanami_'+key+'_v1')
    check(folder.is_dir() and not folder.is_symlink(),'Missing directory '+str(folder))
    table=json.loads(checked(folder/'manifest.json',PINS[key]))
    def read(name):
        check(Path(name).name==name and name in table,'Member '+name)
        return json.loads(checked(folder/name,table[name]))
    return read

def seal(dest,files):
    check(not dest.is_symlink(),'Unsafe output directory')
    data={k:pack(v) for k,v in files.items()}
    data['manifest.json']=pack({k:sha(v) for k,v in data.items()})
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as tmp:
            d=Path(tmp)/'stage';d.mkdir()
            for k,v in data.items():(d/k).write_bytes(v)
            d.rename(dest)
    check(dest.is_dir() and {p.name for p in dest.iterdir()}==set(data)
          and all(not (dest/k).is_symlink() and (dest/k).read_bytes()==v for k,v in data.items()),
          'Existing audit preserved. Content differs.')
    return sha(data['manifest.json'])

def quota_groups(rows):
    strata=defaultdict(list)
    for e,r in sorted(rows.items()):strata[r['scenario'],r['q']].append(e)
    return [(s,g,sum(bool(rows[e]['keep']) for e in g)) for s,g in sorted(strata.items())]

def histogram(rows,groups,y):
    # Distribution of (additional bytes over D, net correct over D).
    hist=Counter({(0,0):1})
    for _,g,k in groups:
        local=Counter()
        for subset in combinations(g,k):
            extra=sum(rows[e]['S_bytes']-rows[e]['D_bytes'] for e in subset)
            local[extra,sum(y[e] for e in subset)]+=1
        nxt=Counter()
        for (b,t),n in hist.items():
            for (d,v),m in local.items():nxt[b+d,t+v]+=n*m
        hist=nxt
    check(sum(hist.values())==prod(comb(len(g),k) for _,g,k in groups),'Policy count')
    return hist

def metrics(hist,observed,base,limit=None):
    vals=Counter()
    extra=0
    for (b,v),n in hist.items():
        if limit is None or b<=limit:
            vals[v]+=n
            extra+=b*n
    n=sum(vals.values());check(vals[observed]>=1,'Gate must be included')
    ge=sum(m for v,m in vals.items() if v>=observed)
    mean=sum(v*m for v,m in vals.items())/n
    return dict(assignments=n,expected_total_bytes=round(base+extra/n,4),
                expected_gain_vs_D=round(mean,8),gate_minus_expected=round(observed-mean,8),
                possible_gain=[min(vals),max(vals)],equal_gain=vals[observed],
                at_least_gate=ge,fraction_at_least_gate=round(ge/n,9))

def unstratified(values,k,t):
    # Label-count diagnostic without scenario, write or byte constraints.
    h=[Counter() for _ in range(k+1)];h[0][0]=1
    for i,g in enumerate(values):
        for j in range(min(k,i+1),0,-1):
            for z,m in h[j-1].items():h[j][z+g]+=m
    check(sum(h[k].values())==comb(len(values),k),'Fixed-count histogram')
    return metrics(Counter({(0,v):n for v,n in h[k].items()}),t,0)

def compare(rows):
    groups=quota_groups(rows)
    selected={e for e,r in rows.items() if r['keep']}
    movable={e for _,g,k in groups if 0<k<len(g) for e in g}
    changing={e for _,g,k in groups if 0<k<len(g) and len({rows[i]['gain'] for i in g})>1 for e in g}
    base=sum(r['D_bytes'] for r in rows.values())
    cap=sum(rows[e]['S_bytes']-rows[e]['D_bytes'] for e in selected)
    def evaluate(y):
        t=sum(y[e] for e in selected)
        h=histogram(rows,groups,y)
        return t,[metrics(h,t,base),metrics(h,t,base,cap)]
    y={e:r['gain'] for e,r in rows.items()}
    t,main=evaluate(y)
    # For H competing with gate T, H-T has nonpositive coefficients
    # on T and nonnegative coefficients elsewhere, for every assignment.
    best,good=evaluate({e:r['guard'][int(e in selected)] for e,r in rows.items()})
    worst,bad=evaluate({e:r['guard'][int(e not in selected)] for e,r in rows.items()})
    for a,b,z in zip(good,bad,main):
        check(a['assignments']==b['assignments']==z['assignments'] and a['at_least_gate']<=b['at_least_gate'],'Sensitivity order')
        z['guarded_fraction_at_least_gate']=[a['fraction_at_least_gate'],b['fraction_at_least_gate']]
        z['guarded_gate_minus_expected']=[b['gate_minus_expected'],a['gate_minus_expected']]
    simple=unstratified(list(y.values()),len(selected),t)
    del simple['expected_total_bytes']
    info=dict(components=len(rows),selected=len(selected),image_writes=sum(rows[e]['q'] for e in selected),
              bytes=base+cap,observed_gain_vs_D=t,guarded_gain_vs_D=[worst,best],strata=len(groups),
              movable_components=len(movable),movable_nonzero_gains=sum(y[e]!=0 for e in movable),
              components_in_strata_with_variable_gain=len(changing),
              fixed_count_only=simple,matched=main[0],matched_at_most_gate_bytes=main[1])
    detail=[dict(scenario=s[0],images_per_dialogue=s[1],n=len(g),k=k,choices=comb(len(g),k),
                 observed_gain=sum(y[i] for i in g if i in selected),gain_counts=dict(Counter(y[i] for i in g)))
            for s,g,k in groups]
    return info,detail

def diagnostic(links,rows,res,judges):
    diff=[t for t in links if not t['discovery'] and t['groups']['first']!=t['groups']['joint']]
    details=[]
    for t in diff:
        g=t['groups'];e=t['e'];r=rows[e]
        vals={k:res[v]['interval'][0] for k,v in g.items()}
        check(vals['joint']==vals['first'],'Unexpected primary contrast')
        check(r['first']!=r['keep'] and len(r['keep'])==len(r['first']),'Control mismatch')
        details.append(dict(episode=e,i=t['i'],cap=t['cap'],scores=vals,
            same_judge_request=judges[g['joint']]==judges[g['first']],
            disjoint_notes=set(r['first']).isdisjoint(r['keep'])))
    def summary(xs):
        return dict(n=len(xs),both_correct=sum(x['scores']['joint'] for x in xs),
            both_wrong=sum(1-x['scores']['joint'] for x in xs),
            identical_judge_requests=sum(x['same_judge_request'] for x in xs),
            different_judge_requests=sum(not x['same_judge_request'] for x in xs),
            D_wrong=sum(1-x['scores']['D'] for x in xs),
            S_correct_D_wrong=sum(x['scores']['S']>x['scores']['D'] for x in xs),
            D_correct_S_wrong=sum(x['scores']['D']>x['scores']['S'] for x in xs),
            S_correct_joint_wrong=sum(x['scores']['S']>x['scores']['joint'] for x in xs))
    eps={x['episode'] for x in details}
    return dict(components=len(eps),disjoint_note_components=len({x['episode'] for x in details if x['disjoint_notes']}),
                all_questions=summary(details),grounding=summary([x for x in details if x['cap']=='reference_resolution_grounding'])),details

def audit(root):
    path=root/'experiments/step33/run_step40d_joint_upload_qa.py'
    ns={'__name__':'verified_step40d','__file__':str(path)}
    exec(compile(checked(path,RUNNER),str(path),'exec'),ns)
    d=SimpleNamespace(**ns)
    c,lock,run,D,S=[reader(root,k) for k in PINS]
    protocol=lock('protocol.json');report=run('summary.json')
    check(protocol['script_sha256']==RUNNER and protocol['step40c_manifest']==PINS['step40c_joint_uploads']
          and protocol['static_run']==PINS['static_calibration_run'] and protocol['sketch_run']==PINS['semantic_sketch_eval_run']
          and report['lock_manifest_sha256']==PINS['step40d_joint_upload_qa_lock'],'Source binding')
    rows=c('details_private.json')
    links=lock('links_private.json');costs=lock('costs_private.json')
    new=run('group_results_private.json');refs=run('judge_links_private.json')
    old=D('group_results_private.json')|S('group_results_private.json')
    ids=D('judge_links_private.json')|S('judge_links_private.json')
    check(set(rows)==set(costs)=={f'C{i:03d}' for i in range(1,41)} and len(links)==160 and
          {(v['e'],v['i']) for v in links}==set(product(rows,range(4))),'Panel scope')
    check(set(new)==set(refs)=={j['group'] for j in lock('jobs_private.json')} and len(new)==80 and not set(old)&set(new),'Group binding')
    prior={ids[t['groups'][arm]] for t in links for arm in ('D','S')}
    fresh=set(refs.values())-prior
    check(len(fresh)==62 and all((refs[k] in prior)==(v['status']=='reused_judge') for k,v in new.items()),'Judge scope')
    x=SimpleNamespace(links=links,costs=costs,old=old,judge_ids=ids)
    replay=d.report(x,new,refs,len(fresh))
    check(all(report[k]==v for k,v in replay.items()),'Step40D score replay')
    res=old|new
    delta=Counter()
    for t in links:
        g=t['groups'];e=t['e'];r=rows[e]
        check(r['discovery']==t['discovery'] and g['trigger_full']==g['S' if r['keep'] else 'D'],'Gate binding')
        check(all(res[k]['interval'] in ([0,0],[1,1]) for k in g.values()),'Unresolved label')
        delta[e]+=res[g['S']]['interval'][0]-res[g['D']]['interval'][0]
        check(costs[e]['trigger_full']==dict(images=r['q'] if r['keep'] else 0,memory_bytes=r['S_bytes'] if r['keep'] else r['D_bytes']),'Cost binding')
    check(all(delta[e]==r['gain'] for e,r in rows.items()),'D/S deltas')
    other={e:r for e,r in rows.items() if not r['discovery']}
    diag,private=diagnostic(links,rows,res,refs)
    check(len(private)==20 and diag['components']==5 and diag['grounding']['n']==5,'Diagnostic coverage')
    outside,so=compare(other);full,sf=compare(rows)
    check((outside['selected'],outside['image_writes'],outside['bytes'],outside['observed_gain_vs_D'],outside['guarded_gain_vs_D'])==(11,55,138339,1,[1,3]),'38-panel totals')
    check((full['selected'],full['image_writes'],full['bytes'],full['observed_gain_vs_D'],full['guarded_gain_vs_D'])==(13,64,148365,3,[3,5]),'40-panel totals')
    summary=dict(status='step40e_trigger_routing_audit_complete',step40d_score_replay=True,
        differing_outside_discovery=diag,excluding_discovery=outside,all_old=full,
        model_calls=0,network_downloads=0,raw_QA_values_read=0,raw_responses_read=0,
        new_pool_histories_decoded=0,test_qa_read=0,original_results_changed=False,
        inference_authorized=False,prospective_evidence=False,scope=PROTOCOL['comparison'],
        script_sha256=sha(Path(__file__).read_bytes()))
    files={'summary.json':summary,'protocol.json':dict(PROTOCOL,manifest_pins=PINS,runner=RUNNER),
           'strata_private.json':dict(excluding_discovery=so,all_old=sf),'different_sets_private.json':private}
    return dict(summary,audit_manifest_sha256=seal(root/OUT,files))

def selftest():
    rows={i:dict(scenario='A' if i<4 else 'B',q=3 if i<4 else 2,keep=i in (0,2,4),
                 D_bytes=200,S_bytes=300+v,gain=y,guard=[a,b]) for i,(v,y,a,b) in enumerate([
                 (1,1,-1,1),(8,0,0,0),(7,0,0,1),(2,-1,-1,0),(3,-1,-1,-1),(5,1,-1,1),(1,0,0,0)])}
    answer,_=compare(rows)
    subsets=[set(h) for h in combinations(rows,3) if sum(i<4 for i in h)==2]
    gate={0,2,4};weighted=lambda h:sum(rows[i]['S_bytes'] for i in h)
    domains=[range(x['guard'][0],x['guard'][1]+1) for x in rows.values()]
    for key,options in [('matched',subsets),('matched_at_most_gate_bytes',[h for h in subsets if weighted(h)<=weighted(gate)])]:
        a=answer[key];n=len(options)
        check(n==a['assignments'],'Assignment count')
        def ranks(v):
            delta=[sum(v[i] for i in s)-sum(v[i] for i in gate) for s in options]
            return round(sum(x>=0 for x in delta)/n,9),round(-sum(delta)/n,8)
        check(ranks([v['gain'] for v in rows.values()])==(a['fraction_at_least_gate'],a['gate_minus_expected']),'Rank check')
        t,g=zip(*(ranks(v) for v in product(*domains)))
        check([min(t),max(t)]==a['guarded_fraction_at_least_gate'] and [min(g),max(g)]==a['guarded_gate_minus_expected'],'Guard extremes')
    fixed,_=compare({i:dict(r,keep=False) for i,r in rows.items()})
    check(fixed['matched']['assignments']==1 and fixed['matched']['fraction_at_least_gate']==1,'Fixed gate')
    loose=unstratified([1]*5+[-1]*4+[0]*29,11,1)
    check(loose['assignments']==1203322288 and loose['at_least_gate']==528289288,'38 components')
    with TemporaryDirectory() as tmp:
        d=Path(tmp)/'test';pin=seal(d,{'result':answer})
        check(seal(d,{'result':answer})==pin,'Repeatability')
        try:seal(d,{'result':None})
        except ValueError:pass
        else:raise ValueError('Overwrite guard failed')
    return dict(status='step40e_self_test_passed',matched_subsets=len(subsets),guard_configurations=prod(map(len,domains)),
        byte_subset_verified=True,shared_unknown_cancellation=True,fixed_count_fraction=loose['fraction_at_least_gate'],model_calls=0)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['self-test','audit'])
    ap.add_argument('--root',type=Path,default=Path.cwd())
    args=ap.parse_args()
    print(json.dumps(selftest() if args.action=='self-test' else audit(args.root.resolve()),indent=2))
