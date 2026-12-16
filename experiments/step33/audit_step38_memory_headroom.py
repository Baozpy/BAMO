#!/usr/bin/env python3
"""Step38A, offline retrospective audit. Standard library, Python 3.9+.
No model, raw QA, image, answer, or test-set access. Do not use oracles as policies.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import tempfile

BASE=Path('results/step33')
OUT=BASE/'yanami_step38_memory_headroom_v1'
PINS={
'development_acquisition_run':'b39ca1e5d92a76f0eef2f493d51f879b5955bec1578eca5495f7a37ab8162306',
'development_qa_protocol':'ed04dbb68003d75fb713a9a1889d8379a0a7c7b6ce504c6cfaa5d6c4997c365a',
'development_qa_run':'06298b66006ed839185fc860c6456854e72344f62b178147e388089200871b62',
'development_compression_completion_lock':'cf14369b6256dd6b17f3a2930e7431b72016cbef8729e3ddf97fd83ef0f201ca',
'development_compression_completion_run':'3ad6418b70ffd9f3e4595f69a90e4cad36fe2e9dfef1697ffdca21c80438205b',
'static_calibration_run':'4d133694063420eb28771198fdc1f2aac02662105a6a5fd5d3d3508316fbdb54',
'semantic_sketch_eval_lock':'6c32667881249a65240b9e79cf87250ec146f69bb2872dabfee61e0718e398e9',
'semantic_sketch_eval_run':'e12d29cc177e4ed5ceb77313770e3cda3b4da0bd66a8a7f526f5140ff8e287b6',
'hybrid_representation_lock':'c8ded9071b883d35cad552352adfde11c3e2db708db1e3306c03a24cf33830cb',
'hybrid_representation_run':'79d8db86fd258bd195711660825305461990e0571ac0e752d37650c008314046',
'representation_controls_lock':'2202a4f3ef528e6c7c307128253fde63c45d48d61ab656c5c3baf1c796f92f58',
'representation_controls_run':'8cd0dfe5745506aee1f68e97fbb41a332d10193ce66bfddca2a6b03e4eb85453'}
A33={'fixed_reference':(233,233),'max_bytes':(235,236),'max_coverage_quality':(235,235),
     'singleton_robust':(235,235),'all_D_text_only':(234,234),'all_M_diagnostic':(240,240),
     'shared_atomic/gated':(234,234),'shared_atomic/ungated':(235,235),
     'atomic_control/gated':(234,234),'atomic_control/ungated':(234,234),
     'structured/gated':(234,234),'structured/ungated':(233,234)}
A35={'reference':(467,469),'all_D':(453,453),'all_S':(462,462),'hybrid':(469,472),
     'matched_bytes_pixels':(457,460),'same_pixels':(457,460)}
BUDGETS=(1,2,3)
def check(ok,msg):
    if not ok:
        raise ValueError(msg)
def encode(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):
    return sha256(b).hexdigest()
def unique(items):
    x=dict(items)
    check(len(x)==len(items),'duplicate key')
    return x
def load(root,k,name):
    folder=root/BASE/('yanami_'+k+'_v1')
    mp=folder/'manifest.json'
    f=folder/name
    check(not any(p.is_symlink() for p in (folder,mp,f)), 'symlink in '+str(folder))
    raw=mp.read_bytes()
    check(sha(raw)==PINS[k],'manifest mismatch '+k)
    h=json.loads(raw,object_pairs_hook=unique)[name]
    data=f.read_bytes()
    check(sha(data)==h,'changed source '+str(f))
    return json.loads(data,object_pairs_hook=unique)

def scores(root,k,n):
    d=load(root,k,'group_results_private.json')
    check(len(d)==n,'group count '+k)
    values={g:tuple(x['interval']) for g,x in d.items()}
    check(all(v in ((0,0),(1,1),(0,1)) for v in values.values()),'bad score '+k)
    return values

class Panel:
    def __init__(self,episodes):
        self.eps=episodes
        self.val={}
        self.by=defaultdict(dict)
        self.policy=defaultdict(dict)
        self.budget={}
        self.owner={}
    def extend(self,v):
        check(not set(v).intersection(self.val),'group overlap')
        self.val.update(v)
    def add(self,e,b,p,limit,arm,cost,ids):
        ids=tuple(ids)
        check(e in self.eps and b in BUDGETS and self.budget.setdefault((e,b),limit)==limit,'episode or cap')
        check(arm and set(arm)<=set('DLSM') and 0<cost and (cost<=limit or p=='all_M_diagnostic'),'invalid arm or cost '+p)
        check(len(set(ids))==len(ids)==4,'four scores required')
        for i,g in enumerate(ids):
            check(g in self.val and self.owner.setdefault(g,(e,i))==(e,i),'unbound or cross-question group')
        check(self.by[e].setdefault(arm,(cost,ids))==(cost,ids),'arm reused with different bytes or IDs')
        check(p not in self.policy[e,b],'duplicate policy '+p)
        self.policy[e,b][p]=arm
    def verify(self,expected,extra=()):
        check(set(self.owner)==set(self.val),'unlinked score')
        for e in self.eps:
            check(len({len(a) for a in self.by[e]})==1,'arm length')
            for b in BUDGETS:
                check(set(self.policy[e,b])==set(expected)|set(extra),'policy coverage')
        for p,target in expected.items():
            ids=[g for (e,b),row in self.policy.items() for g in self.by[e][row[p]][1]]
            actual=tuple(sum(self.val[g][i] for g in ids) for i in (0,1))
            check(actual==target,'published total mismatch %s: %s vs %s'%(p,actual,target))

def d33(root):
    x=Panel(['D%03d'%i for i in range(1,21)])
    lookup={}
    for lock,run,n in [('development_qa_protocol','development_qa_run',752),
                       ('development_compression_completion_lock','development_compression_completion_run',36)]:
        groups=load(root,lock,'generation_plan_private.json')
        v=scores(root,run,n)
        check(len(groups)==n and {r['group'] for r in groups}==set(v),'development links')
        x.extend(v)
        for r in groups:
            k=(r['episode'],r['allocation'],r['qa_index'])
            check(r['group']==sha(encode(['step33_development_DSU_v1',*k])) and k not in lookup,'group identity')
            lookup[k]=r['group']
    orig=load(root,'development_acquisition_run','budget_decisions_private.json')
    extras=load(root,'development_compression_completion_run','candidate_decisions_private.json')
    check(len(orig)==720 and len(extras)==1080,'development rows')
    for source,records in [('original',orig),('supplement',extras)]:
        for r in records:
            e,b,a=r['episode'],r['budget_index'],r['allocation']
            name=r['policy'] if source=='original' else 'compression/'+r['method']+'/'+r['level']
            x.add(e,b,name,r['budget'],a,r['memory_bytes'],[lookup[e,a,i] for i in range(4)])
    names={k for k in x.policy['D001',1] if k.startswith('compression/')}
    check(len(names)==18,'supplement families')
    # Validate the 12 original families independently against the aggregate archive.
    x.verify(A33,names)
    return x

def c35(root):
    x=Panel(['C%03d'%i for i in range(1,41)])
    for k,n in [('static_calibration_run',480),('semantic_sketch_eval_run',160),
                ('hybrid_representation_run',208),('representation_controls_run',80)]:
        v=scores(root,k,n)
        if k=='static_calibration_run':
            groups=load(root,k,'bound_generation_plan_private.json')
        else:
            groups=load(root,k[:-3]+'lock','generation_plan_private.json')
        check(len(groups)==n and {g['group'] for g in groups}==set(v),'plan coverage '+k)
        for g in groups:
            x.owner[g['group']]=(g['episode'],g['qa_index'])
        x.extend(v)
    planned=x.owner.copy()
    x.owner.clear()
    rows=load(root,'representation_controls_lock','decisions_private.json')
    check(len(rows)==120,'controls decisions')
    for r in rows:
        e,b=r['episode'],r['budget_index']
        arms=dict(reference=r['reference'],all_D=r['all_D'],all_S='S'*len(r['all_D']),hybrid=r['allocation'],
                  same_pixels=r['same_pixels_allocation'],matched_bytes_pixels=r['matched_bytes_pixels_allocation'])
        check(arms['same_pixels']==arms['hybrid'].replace('S','D'),'pixel matching')
        for p,a in arms.items():
            prefix='sketch' if p=='all_S' else p
            ids=r[prefix+'_groups']
            if p in ('reference','all_D','all_S'):
                expect=[sha(encode(['step35_all_S_v1',e,i] if p=='all_S' else
                          ['step34_static_calibration_v1',e,a,i])) for i in range(4)]
                check(ids==expect,'static or sketch binding')
            x.add(e,b,p,r['budget'],a,r[prefix+'_bytes'],ids)
    check(planned==x.owner,"episode or question link mismatch")
    x.verify(A35)
    return x

def span(values):
    v=list(values)
    return [min(v),max(v)]
def add_ranges(items):
    data=list(items)
    return [sum(z[i] for z in data) for i in range(2)]
def summarize(rows):
    return {k:span(r[k] for r in rows) for k in rows[0]}
def pp(v,n):
    return [round(100*x/n,5) for x in v]

def opportunity(x,anchor,cap_mode):
    # All previously scored arms for the episode, including arms observed at a different budget.
    # Never import a QA score from another topic or an over-cap diagnostic.
    details=[]
    counts=Counter()
    for e in x.eps:
        library=x.by[e]
        available={arm for b in BUDGETS for p,arm in x.policy[e,b].items() if p!='all_M_diagnostic'}
        contexts=[]
        for b in BUDGETS:
            a0=x.policy[e,b][anchor]
            cost=library[a0][0]
            cap=cost if cap_mode=='anchor_bytes' else x.budget[e,b]
            candidates=tuple(sorted(a for a in available if library[a][0]<=cap))
            check(a0 in candidates,'anchor missing')
            contexts.append((a0,candidates,cost))
        ids=sorted({g for _,arms,_ in contexts for a in arms for g in library[a][1]})
        variables=[g for g in ids if x.val[g][0]!=x.val[g][1]]
        check(len(variables)<=16,'too many unknowns for exact per-episode enumeration')
        scenarios=[]
        for bits in product((0,1),repeat=len(variables)):
            v={g:x.val[g][0] for g in ids}
            v.update(zip(variables,bits))
            q={a:tuple(v[g] for g in library[a][1]) for a in set().union(*(set(r[1]) for r in contexts))}
            totals={a:sum(y) for a,y in q.items()}
            per=[]
            for a0,arms,c0 in contexts:
                best=max(totals[a] for a in arms)
                worst=min(totals[a] for a in arms)
                byquestion=sum(max(q[a][i] for a in arms) for i in range(4))
                safe=[a for a in arms if all(v1>=v0 for v1,v0 in zip(q[a],q[a0]))]
                per.append(dict(anchor_correct=totals[a0],best_joint_correct=best,
                    joint_gain=best-totals[a0],extra_if_qa_visible=byquestion-best,
                    varied_scores=int(best!=worst),has_improvement=int(best>totals[a0]),
                    gain_without_any_question_loss=max(totals[a] for a in safe)-totals[a0],
                    bytes_saved_preserving_every_answer=c0-min(library[a][0] for a in safe)))
            scenarios.append(per)
        sums=[{k:sum(t[k] for t in per) for k in per[0]}|{'episodes_with_gain':int(any(t['joint_gain'] for t in per))} for per in scenarios]
        details.append(dict(episode=e,all=summarize(sums),
                    budgets=[summarize([p[j] for p in scenarios]) for j in range(3)],
                    candidate_counts=[len(c[1]) for c in contexts],anchor_bytes=sum(c[2] for c in contexts)))
        counts.update(len(c[1]) for c in contexts)
    def agg(rows):
        return {k:add_ranges(row[k] for row in rows) for k in rows[0]}
    total=agg([z['all'] for z in details])
    n=12*len(details)
    bybudget=[agg([d['budgets'][i] for d in details]) for i in range(3)]
    result=dict(slots=n,anchor_correct=total['anchor_correct'],best_joint_correct=total['best_joint_correct'],
        joint_gain=total['joint_gain'],joint_gain_pp=pp(total['joint_gain'],n),
        episodes_with_gain=total['episodes_with_gain'],varied_score_decisions=total['varied_scores'],
        no_question_loss_gain=total['gain_without_any_question_loss'],
        extra_if_qa_visible=total['extra_if_qa_visible'],
        potential_saving_pct=pp(total['bytes_saved_preserving_every_answer'],sum(d['anchor_bytes'] for d in details)),
        by_budget_gain=[v['joint_gain'] for v in bybudget],candidate_count_histogram=dict(sorted(counts.items())))
    return result,details

def compare_budget_only(x,names):
    # A single named policy must be used for every episode at a given budget.
    # Solve both oracles under the SAME completion of every physical group.
    names=sorted(names)
    totals=Counter()
    count=0
    variants=[]
    for e in x.eps:
        lib=x.by[e]
        observed={a for b in BUDGETS for p,a in x.policy[e,b].items() if p!='all_M_diagnostic'}
        ids=sorted({g for a in observed for g in lib[a][1]})
        vars_=[g for g in ids if x.val[g][0]!=x.val[g][1]]
        count+=len(vars_)
        check(count<=16,'unexpected number of unknown IDs in original panel')
        initial={g:x.val[g][0] for g in ids}
        local=set()
        for bits in product((0,1),repeat=len(vars_)):
            v=initial|dict(zip(vars_,bits))
            pts={a:sum(v[g] for g in lib[a][1]) for a in observed}
            row=[]
            for b in BUDGETS:
                row.append(max(pts[a] for a in observed if lib[a][0]<=x.budget[e,b]))
                row.extend(pts[x.policy[e,b][p]] for p in names)
            local.add(tuple(row))
        if len(local)>1:
            variants.append(sorted(local))
        else:
            totals.update(dict(enumerate(next(iter(local)))))
    step=len(names)+1
    results=[]
    for scenario in product(*variants):
        values=[totals[i]+sum(item[i] for item in scenario) for i in range(3*step)]
        best=[max(values[i+1:i+step]) for i in range(0,len(values),step)]
        joint=sum(values[::step])
        check(joint>=sum(best),'oracle regression')
        results.append(dict(budget_only_correct=sum(best),joint_correct=joint,extra_correct=joint-sum(best)))
    out=summarize(results)
    out['extra_pp']=pp(out['extra_correct'],len(x.eps)*12)
    out['slots']=len(x.eps)*12
    out['policies_by_budget']=names
    out['eligible_unknown_groups']=count
    return out

def neighbor_audit(x):
    # Deduplicate across budgets, compare single-coordinate substitutions, sorted by byte cost.
    pairs=defaultdict(Counter)
    for e in x.eps:
        lib=x.by[e]
        arms=sorted({a for b in BUDGETS for p,a in x.policy[e,b].items() if p!='all_M_diagnostic'},
                    key=lambda a:(lib[a][0],a))
        for a,b in combinations(arms,2):
            diff=[i for i in range(len(a)) if a[i]!=b[i]]
            if len(diff)!=1:
                continue
            j=diff[0]
            ca,ga=lib[a]
            cb,gb=lib[b]
            c=Counter(gb)
            c.subtract(ga)
            lo,hi=[sum(w*x.val[g][int((w>0)==bool(end))] for g,w in c.items()) for end in (0,1)]
            label='gain' if lo>0 else 'loss' if hi<0 else 'tie' if lo==hi==0 else 'unknown'
            pairs[a[j]+('->' if cb>ca else '=')+b[j]][label]+=1
    return {k:dict(v) for k,v in sorted(pairs.items())}

def analyze(x,anchors):
    report=dict(episodes=len(x.eps),unique_groups=len(x.val),unknown_groups=sum(a!=b for a,b in x.val.values()),
                single_slot_changes=neighbor_audit(x))
    detail={}
    for anchor in anchors:
        for mode in ('anchor_bytes','budget'):
            name=anchor+'__'+mode
            report[name],detail[name]=opportunity(x,anchor,mode)
    return report,detail

def seal(root,files):
    mp=encode({n:sha(v) for n,v in files.items()})
    allfiles=dict(files,**{'manifest.json':mp})
    out=root/OUT
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=out.parent) as t:
            stage=Path(t)/'out'
            stage.mkdir()
            for n,v in allfiles.items():
                (stage/n).write_bytes(v)
            stage.rename(out)
    check(out.is_dir() and not out.is_symlink() and {x.name for x in out.iterdir()}==set(allfiles) and
          all(not (out/n).is_symlink() and (out/n).read_bytes()==v for n,v in allfiles.items()),
          'different existing output preserved')
    return sha(mp)

def run(root):
    d=d33(root)
    c=c35(root)
    rd,dd=analyze(d,['max_coverage_quality','fixed_reference'])
    rc,dc=analyze(c,['hybrid','all_S','matched_bytes_pixels'])
    rd['vs_budget_only_original']=compare_budget_only(d,set(A33)-{'all_M_diagnostic'})
    rd['vs_budget_only_all_observed']=compare_budget_only(d,set(d.policy['D001',1])-{'all_M_diagnostic'})
    rc['vs_budget_only_all_observed']=compare_budget_only(c,set(A35))
    for result in (rd,rc):
        check(result['vs_budget_only_all_observed']['joint_correct']==next(v['best_joint_correct'] for k,v in result.items() if k.endswith('__budget')),'joint oracle mismatch')
    check(rd['vs_budget_only_original']['budget_only_correct']==[237,237],'Step33 per-budget replay')
    check(rc['vs_budget_only_all_observed']['budget_only_correct']==[470,472],'Step35 per-budget replay')
    summary=dict(status='step38a_observed_memory_headroom_complete',
        development_20=rd,previously_observed_exploratory_40=rc,source_pins=PINS,
        script_sha256=sha(Path(__file__).read_bytes()),model_calls=0,network_downloads=0,
        raw_qa_values_read=0,test_qa_values_read=0,prior_former_calibration_scores_reused=True,
        calibration_authorized=False,inference_authorized=False,original_results_changed=False,
        limitations=['Retrospective selection among observed arms, not attainable prospective accuracy.',
          'One arm serves all four questions per episode and budget. Repeated budgets are dependent.',
          'Original interval scores only. Unknown completions shared by generation group, no statistical confidence claim.',
          'Representation bytes exclude inference and precomputation costs. All-M diagnostic excluded as a source.',
          'Single-slot comparisons are sparse and selected, not a global estimate of image utility.',
          'Verified consumed files and pinned parent manifests only. No raw journals or test data.'])
    pin=seal(root,{'summary.json':encode(summary),'episode_ranges_private.json':encode(dict(D=dd,C=dc))})
    return dict(summary,audit_manifest_sha256=pin)

def self_test():
    x=Panel(['D001'])
    for arm,cost,s in [('DD',1,[1,0,0,0]),('DL',2,[0,1,0,0]),('LL',3,[1,1,2,0])]:
        ids=[arm+str(i) for i in range(4)]
        x.extend({g:((z,z) if z<2 else (0,1)) for g,z in zip(ids,s)})
        for b in BUDGETS:
            x.add('D001',b,arm,3,arm,cost,ids)
    r,_=opportunity(x,'DL','anchor_bytes')
    check(r['joint_gain']==[0,0] and r['extra_if_qa_visible']==[3,3],'question leakage')
    r,_=opportunity(x,'DL','budget')
    check(r['joint_gain']==[3,6] and r['episodes_with_gain']==[1,1],'joint gain')
    r,_=opportunity(x,'LL','budget')
    check(r['joint_gain']==[0,0] and r['anchor_correct']==[6,9],'shared unknown')
    check(compare_budget_only(x,['DD','LL'])['extra_correct']==[0,0],'shared unknown across policies')
    # A policy shared across episodes cannot choose the two different winners.
    y=Panel(['e1','e2'])
    for e in y.eps:
        for a in ('D','L'):
            keys=[e+a+str(i) for i in range(4)]
            yes=int((e=='e1')==(a=='D'))
            y.extend({k:(yes,yes) for k in keys})
            for b in BUDGETS:
                y.add(e,b,a,20,a,10 if a=='D' else 20,keys)
    check(compare_budget_only(y,['D','L'])['extra_correct']==[12,12],'different winners')
    check(opportunity(y,'D','anchor_bytes')[0]['joint_gain']==[0,0],'anchor cost')
    check(opportunity(y,'D','budget')[0]['joint_gain']==[12,12],'cap cost')
    check(neighbor_audit(x)=={'D->L':{'tie':1,'gain':1}},'neighborhood')
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)
        (root/BASE).mkdir(parents=True)
        check(seal(root,{'x':b'1'})==seal(root,{'x':b'1'}),'replay')
        try:
            seal(root,{'x':b'2'})
        except ValueError:
            pass
        else:
            raise AssertionError('changed output accepted')
    return dict(status='step38a_self_test_passed',model_calls=0)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['self-test','audit'])
    p.add_argument('--root',type=Path,default=Path.cwd())
    args=p.parse_args()
    if args.action=='self-test':
        out=self_test()
    else:
        data=run(args.root.resolve())
        out={k:v for k,v in data.items() if k not in ('source_pins','limitations')}
        for k in ('development_20','previously_observed_exploratory_40'):
            out[k]={key:({a:b for a,b in val.items() if a not in ('policies_by_budget','candidate_count_histogram')} if isinstance(val,dict) else val) for key,val in data[k].items() if not key.endswith('__budget')}
    print(json.dumps(out,indent=2))
