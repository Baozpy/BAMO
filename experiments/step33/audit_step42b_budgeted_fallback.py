#!/usr/bin/env python3
"""BAMO 42B: sealed Step42A replay, budgeted abstention-trigger fallback and
metadata-only L-image feasibility. No new generation or judge, no new writes.
This is a descriptive query-time counterfactual with external M availability,
not a prospective selector, retained-storage saving, or new benchmark score.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product, combinations
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

BASE=Path('results/step33')
OUT=BASE/'yanami_step42b_budgeted_fallback_audit_v1'
PARENT='15687e479d3adbf3b23ab7e9b00c8bff6c057373babfdb8011c8f68d0ec31758'
LOCK='bab8121b58e587255665158e04c5ab0a95941aeb65a263e4002dd42bf2a382ed'
RUN='70c73650df679cc81ecc432996a5d463679d7b118a25a0b9ac4a376cf058acde'
S='S_target_bridge'
M='M_target'
Q=('A','B')
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,
    raw_source_qa_values_read=0,test_qa_read=0,new_pool_histories_decoded=0,L_pixels_decoded=0,
    original_results_changed=False,prospective_evidence=False,calibration_authorized=False,
    independent_human_gold=False,context_truncation_certified=False,inference_authorized=False)
SCOPE=('Frozen old 38-component, 76-question panel. The rule first reads the existing S response; '
       'only an exact UNKNOWN triggers replacement by the separately evaluated target M response '
       'if M fits the per-query original memory-byte cap. No original question answers or scores '
       'enter the trigger; old authored question identity selects the target. This is offline '
       'counterfactual replay, not a live two-stage pipeline, independent evaluation or a risk guarantee. '
       'The pixel archive must remain accessible; no total persistent-memory savings follow.')

def check(c,m):
    if not c:raise ValueError(m)
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def parent(root):
    p=root/'experiments/step33/run_step42a_visual_reference.py'
    check(p.is_file() and not p.is_symlink(),'Missing Step42A script')
    b=p.read_bytes();check(sha(b)==PARENT,'Step42A script hash mismatch')
    ns={'__name__':'pinned42a','__file__':str(p)}
    exec(compile(b,str(p),'exec'),ns)
    return SimpleNamespace(**ns)

def replay(v,d,x,ld,lr,rd,rr,lock_pin):
    check(set(ld)==set(x.files) and all(lr(n)==value for n,value in x.files.items()),'Reconstructed lock differs')
    expected_auth=dict(lock_manifest_sha256=lock_pin,audit_manifest_sha256=v.AUDIT,
        script_sha256=v.own(),authorized_generation=len(x.jobs),authorized_judge=0)
    check(rr('authorization.json')==expected_auth,'Authorization identity')
    wanted={'authorization.json','scores_private.json','summary.json'}
    results={}
    for j in x.jobs:
        k=j['request_sha256'];body=x.bodies[k]
        check(k not in results and sha(enc(body))==k,'Request reconstruction')
        ip='generation/intents/'+k+'.json';rp='generation/receipts/'+k+'.json'
        wanted.update((ip,rp))
        i=rr(ip);r=rr(rp)
        check(i==r['intent']==dict(cell=k,model=d.TAG,digest=d.DIGEST,request_sha256=k),'Receipt binding')
        z=r['result']
        # The pinned actual run has 152 operationally compatible generated
        # responses: one is malformed under the exact A/B/UNKNOWN parser.
        check(z['status']=='generated' and z['scoreable'] is True and z['operational_compatible'] is True,
            'Unexpected unscoreable operational receipt; inspect rather than silently repair')
        t=z['telemetry'];answer=z['candidate_answer']
        check(t['operational_compatible'] is True and t['done_reason']=='stop' and all(t['checks'].values()) and
            t['reported_model']['digest']==d.DIGEST and t['reported_model']['context_length']==32768 and
            t['reported_model']['identity_matches'] is True,'Telemetry identity')
        check(isinstance(answer,str) and t['output_sha256']==sha(answer.encode()) and
            t['output_bytes']==len(answer.encode()),'Stored answer hash')
        check(isinstance(z.get('response_sha256'),str) and len(z['response_sha256'])==64 and
            isinstance(z.get('wall_seconds'),(int,float)) and z['wall_seconds']>=0,'Response/wall receipt')
        results[k]=z
    check(set(rd)==wanted,'Sealed run member coverage')
    summary,scores=v.report(d,x,results)
    summary.update(lock_manifest_sha256=lock_pin,audit_manifest_sha256=v.AUDIT,old_run_manifest_sha256=v.OLD_RUN)
    check(summary==rr('summary.json') and scores==rr('scores_private.json'),'Exact summary or score replay differs')
    return summary,scores

def plan_lookup(root,m):
    binding=m.b.source(root,'static_calibration_lock','binding_private.json')
    plans=m.b.source(root,'context_plan','context_plans_private.json')
    by={(p['scenario'],p['sample_id']):p for p in plans}
    check(len(by)==len(plans)==377,'Pinned context plan count')
    return {ep:by[r['scenario'],r['sample_id']] for ep,r in binding.items() if ep not in ('C002','C034')}

def make_rows(v,jobs,scores,plans):
    idx={(j['episode'],j['question_role'],j['arm']):j for j in jobs}
    keys=sorted({(j['episode'],j['question_role']) for j in jobs})
    check(len(idx)==len(jobs)==2*len(keys),'Pair coverage')
    check(set(plans)=={ep for ep,q in keys},'Plan episode scope')
    rows=[]
    for ep,q in keys:
        s=idx[ep,q,S];m=idx[ep,q,M];p=plans[ep];caps=p['budget_caps']
        check(len(caps)==3 and all(type(c) is int and c>0 for c in caps) and caps[0]<caps[1]<caps[2],'Three strict budget caps required')
        check(all(s[k]==m[k] for k in ('scenario','alias','target_M_sha256','expected','history_bytes','question_sha256')),'Paired identity')
        check(m['scenario']==p['scenario'] and m['history_bytes']==p['history_bytes'],'History identity')
        aliases=[a['alias'] for a in p['alias_map']]
        check(len(aliases)==len(set(aliases))==len(p['image_payloads']),'Alias table')
        payload=p['image_payloads'][aliases.index(m['alias'])]
        check(payload['M_sha256']==m['target_M_sha256'] and payload['M_bytes']==m['image_bytes'],'M payload identity')
        check(type(payload['L_bytes']) is int and 0<payload['L_bytes']<payload['M_bytes'] and
            isinstance(payload['L_sha256'],str) and len(payload['L_sha256'])==64,'L metadata')
        ss=scores[s['request_sha256']];ms=scores[m['request_sha256']]
        for j in (s,m):
            check(j['memory_bytes']==j['history_bytes']+j['image_bytes']+j['note_block_bytes'],'Byte accounting')
            check([i for i,c in enumerate(caps) if j['memory_bytes']<=c]==j['budget_fits_zero_based_indices'],'Budget replay')
        check(s['budget_fits_zero_based_indices']==[0,1,2] and s['image_bytes']==0 and
            s['note_block_bytes']>0 and m['note_block_bytes']==0,'S baseline feasibility')
        check(m['attachment_hashes']==[payload['M_sha256']] and s['attachment_hashes']==[],'Modality binding')
        lcost=m['history_bytes']+payload['L_bytes']
        rows.append(dict(episode=ep,q=q,scenario=m['scenario'],alias=m['alias'],M_sha256=m['target_M_sha256'],
            L_sha256=payload['L_sha256'],budget_caps=caps,
            S=v.category(ss),M=v.category(ms),S_interval=ss['interval'],M_interval=ms['interval'],
            S_memory_bytes=s['memory_bytes'],M_memory_bytes=m['memory_bytes'],L_memory_bytes=lcost,
            S_note_bytes=s['note_block_bytes'],M_image_bytes=m['image_bytes'],L_image_bytes=payload['L_bytes'],
            S_body_bytes=s['serialized_body_bytes'],M_body_bytes=m['serialized_body_bytes']))
    return rows

def fits(r,a,b):
    return b is None or r[a+'_memory_bytes']<=r['budget_caps'][b]

def aggregate(rows,chosen):
    """Chosen is the set of indices at which M replaces S. This represents
    a two-call policy, with S always evaluated first and M only if selected."""
    n=len(rows);co=Counter();correct=[0,0];inc=[0,0]
    retrieval_bytes=0;total_memory=0;total_body=0;final_memory=0;max_memory=0
    transitions=Counter();per_episode=defaultdict(lambda:[0,0])
    for i,r in enumerate(rows):
        a='M' if i in chosen else 'S'
        z=r[a+'_interval'];cat=r[a];s=r['S_interval']
        co[cat]+=1;correct=[correct[k]+z[k] for k in (0,1)]
        g=[z[0]-s[1],z[1]-s[0]] if a=='M' else [0,0]
        inc=[inc[k]+g[k] for k in (0,1)]
        for k in (0,1):per_episode[r['episode']][k]+=g[k]
        # Logical per-request memory sums count repeated history once per call.
        # Peak treats the second request as a replacement, never S+M jointly.
        first=r['S_memory_bytes'];last=r[a+'_memory_bytes']
        max_memory=max(max_memory,first,last);final_memory+=last
        total_memory+=first+(last if i in chosen else 0)
        total_body+=r['S_body_bytes']+(r['M_body_bytes'] if i in chosen else 0)
        if i in chosen:
            retrieval_bytes+=r['M_image_bytes'];transitions[r['S']+'->'+r['M']]+=1
    signs=Counter('win' if lo>0 else 'loss' if hi<0 else 'tie' if lo==hi==0 else 'ambiguous'
                  for lo,hi in per_episode.values())
    return dict(correct_bounds=correct,accuracy_bounds=[x/n for x in correct],
        categories={k:co[k] for k in ('correct','wrong','abstain','unresolved')},
        net_correct_vs_S=inc,component_sign_counts=dict(signs),fallback_count=len(chosen),
        hypothetical_request_count=n+len(chosen),retrieved_M_payload_bytes=retrieval_bytes,
        sum_logical_request_memory_bytes=total_memory,sum_serialized_request_body_bytes=total_body,
        sum_final_request_memory_bytes=final_memory,max_single_request_memory_bytes=max_memory,
        transitions_on_fallback=dict(transitions))

def fixed_hist(gains,k):
    """Exact integer multiplicities for gain from choosing k distinct indices."""
    check(0<=k<=len(gains),'Subset count')
    dp=[Counter() for _ in range(k+1)];dp[0][0]=1
    for i,g in enumerate(gains,1):
        for j in range(min(i,k),0,-1):
            for old,count in list(dp[j-1].items()):dp[j][old+g]+=count
    check(sum(dp[k].values())==math.comb(len(gains),k),'Subset DP denominator')
    return dp[k]
def conv(a,b):
    c=Counter()
    for x,n in a.items():
        for y,m in b.items():c[x+y]+=n*m
    return c

def completion_random(rows,eligible,chosen,stratified):
    """Complete each unresolved physical S/M outcome once per configuration,
    shared by gate and every random subset. No assumption on unknown truth.
    Counts match M re-evaluations, not bytes or component-level assignments."""
    check(chosen<=eligible,'Gate outside eligible set')
    unknown=[(i,a) for i in sorted(eligible) for a in ('S','M') if rows[i][a+'_interval']==[0,1]]
    check(len(unknown)<=8,'Too many unresolved cells for exact completion audit')
    groups=defaultdict(list)
    for i in sorted(eligible):groups[rows[i]['scenario'] if stratified else 'all'].append(i)
    counts={k:sum(i in chosen for i in v) for k,v in sorted(groups.items())}
    cases=[]
    for bits in product((0,1),repeat=len(unknown)):
        vals=dict(zip(unknown,bits))
        def gain(i):
            r=rows[i];return vals.get((i,'M'),r['M_interval'][0])-vals.get((i,'S'),r['S_interval'][0])
        hist=Counter({0:1})
        for k,indices in sorted(groups.items()):hist=conv(hist,fixed_hist([gain(i) for i in indices],counts[k]))
        total=sum(hist.values());obs=sum(gain(i) for i in chosen)
        exp=Fraction(sum(g*n for g,n in hist.items()),total)
        tail=Fraction(sum(n for g,n in hist.items() if g>=obs),total)
        cases.append(dict(completion=list(bits),gate_gain=obs,expected_gain=float(exp),
            gate_minus_expected=float(Fraction(obs)-exp),min_gain=min(hist),max_gain=max(hist),
            fraction_at_least_gate=float(tail),assignments=total))
    check(len({c['assignments'] for c in cases})==1,'Assignment denominator varies')
    extrema=lambda k:[min(c[k] for c in cases),max(c[k] for c in cases)]
    return dict(eligible=len(eligible),matched_count=len(chosen),stratified_by_scenario=stratified,
        strata={k:dict(eligible=len(indices),chosen=counts[k]) for k,indices in sorted(groups.items())},
        assignments=cases[0]['assignments'],unresolved_physical_slots=len(unknown),completion_configurations=len(cases),
        gate_gain_bounds=extrema('gate_gain'),expected_random_gain_bounds=extrema('expected_gain'),
        gate_minus_expected_bounds=extrema('gate_minus_expected'),hindsight_best_matched_gain_bounds=extrema('max_gain'),
        worst_matched_gain_bounds=extrema('min_gain'),fraction_random_at_least_as_good_bounds=extrema('fraction_at_least_gate'),
        scope='Uniform query choices among eligible indices, equal fallback call count, not byte-matched; fixed-outcome descriptive ranks, not population p-values.')

def analyze(rows):
    check(rows and len({(r['episode'],r['q']) for r in rows})==len(rows),'Row coverage')
    n=len(rows)
    trigger={i for i,r in enumerate(rows) if r['S']=='abstain'}
    check(all(rows[i]['S_interval']==[0,0] for i in trigger),'Only exact UNKNOWN triggers')
    s=aggregate(rows,set());m_direct={k:sum(r['M_interval'][i] for r in rows) for k,i in [('lower',0),('upper',1)]}
    cost=dict(S_query_memory_bytes=sum(r['S_memory_bytes'] for r in rows),
        L_query_memory_bytes=sum(r['L_memory_bytes'] for r in rows),M_query_memory_bytes=sum(r['M_memory_bytes'] for r in rows),
        S_serialized_note_bytes=sum(r['S_note_bytes'] for r in rows),L_payload_bytes=sum(r['L_image_bytes'] for r in rows),
        M_payload_bytes=sum(r['M_image_bytes'] for r in rows),M_direct_serialized_body_bytes=sum(r['M_body_bytes'] for r in rows))
    tables={}
    for b in (0,1,2,None):
        eligible={i for i,r in enumerate(rows) if fits(r,'M',b)}
        lfit={i for i,r in enumerate(rows) if fits(r,'L',b)}
        chosen=trigger&eligible
        conditional=aggregate(rows,chosen)
        full=aggregate(rows,eligible)
        # The feasibility-only comparator can select representation before any
        # query generation, so it needs one request, not two.
        budget_direct=dict(correct_bounds=full['correct_bounds'],accuracy_bounds=full['accuracy_bounds'],
            categories=full['categories'],net_correct_vs_S=full['net_correct_vs_S'],
            M_query_count=len(eligible),hypothetical_request_count=n,
            sum_logical_request_memory_bytes=full['sum_final_request_memory_bytes'],
            sum_serialized_request_body_bytes=sum(r['M_body_bytes'] if i in eligible else r['S_body_bytes'] for i,r in enumerate(rows)),
            max_single_request_memory_bytes=max(r['M_memory_bytes'] if i in eligible else r['S_memory_bytes'] for i,r in enumerate(rows)))
        check(conditional['net_correct_vs_S'][0]>=0,'Known-correct S answer replaced')
        random=completion_random(rows,eligible,chosen,False)
        strat=completion_random(rows,eligible,chosen,True)
        check(random['gate_gain_bounds']==strat['gate_gain_bounds']==conditional['net_correct_vs_S'],'Paired gain replay')
        tables['unrestricted' if b is None else str(b)]=dict(
            original_budget_zero_based_index=b,
            S_fits=n,M_fits=len(eligible),L_metadata_fits=len(lfit),
            S_abstentions_total=len(trigger),S_abstentions_M_fits=len(chosen),S_abstentions_L_fits=len(trigger&lfit),
            M_blocked_S_abstentions=len(trigger-chosen),L_fits_but_M_not=len(lfit-eligible),
            S_abstentions_L_fits_but_M_not=len((trigger&lfit)-eligible),
            abstention_gate=conditional,budget_direct_M_else_S=budget_direct,
            matched_random= random,scenario_matched_random=strat)
    # Direct M baseline consumed 76 slots, not the two-stage always-upgrade cost.
    direct_counts=Counter(r['M'] for r in rows)
    per_scenario={}
    for sc in sorted({r['scenario'] for r in rows}):
        ix={i for i,r in enumerate(rows) if r['scenario']==sc}
        selected=[rows[i] for i in sorted(ix)]
        per_scenario[sc]=dict(questions=len(ix),S_correct=sum(r['S_interval'][0] for r in selected),
            M_correct_bounds=[sum(r['M_interval'][k] for r in selected) for k in (0,1)],
            S_abstentions=sum(r['S']=='abstain' for r in selected),
            L_fit_counts=[sum(fits(r,'L',b) for r in selected) for b in (0,1,2)],
            M_fit_counts=[sum(fits(r,'M',b) for r in selected) for b in (0,1,2)])
    return dict(components=len({r['episode'] for r in rows}),questions=n,
        S_only=s,M_direct=dict(correct_bounds=[m_direct['lower'],m_direct['upper']],
            categories={k:direct_counts[k] for k in ('correct','wrong','abstain','unresolved')},
            hypothetical_request_count=n),budget_replay=tables,
        representation_cost_metadata=cost,by_scenario=per_scenario,
        cost_scope='The first S request and optional second M request are separately charged. Single-request peak is logical memory bytes only. L projected from pinned L byte lengths; no L inference or actual L image decode. The backing M archive and S notes must still be retained or otherwise obtainable. No actual sequential latency, write savings, token, GPU, simultaneous memory or independent test claim.',
        scope=SCOPE)

def audit(root):
    check(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    v=parent(root);d,e,m=v.dependencies(root)
    ld,lr=e.tree_reader(root/v.LOCK,LOCK);rd,rr=e.tree_reader(root/v.RUN,RUN)
    x=v.prepare(root,d,e,m)
    summary,scores=replay(v,d,x,ld,lr,rd,rr,LOCK)
    check(summary['generation_status_counts']=={'scored':129,'abstain':22,'invalid_format':1} and
        summary['primary_resolved_recovery']==dict(both_correct=51,M_only_correct=19,S_only_correct=1,both_noncorrect=4,unresolved_pair=1),
        'Unexpected terminal counts')
    main=summary['overall']
    check(main['policies'][S]['correct_bounds']==[52,52] and main['policies'][M]['correct_bounds']==[70,71] and
        main['contrasts']['S_target_bridge_minus_target']['net_correct']==[0,0] and
        main['contrasts']['S_target_bridge_minus_target']['question_sign_counts']=={'tie':76},
        'Unexpected endpoint/bridge replay')
    rows=make_rows(v,x.jobs,scores,plan_lookup(root,m))
    check(len(rows)==76 and len({r['M_sha256'] for r in rows})==76,'Panel image coverage')
    result=analyze(rows)
    check(result['budget_replay']['0']['M_fits']==0 and result['budget_replay']['1']['M_fits']==11 and
        result['budget_replay']['2']['M_fits']==75,'Pinned M budget counts')
    check(result['budget_replay']['unrestricted']['abstention_gate']['correct_bounds']==[70,71] and
        result['budget_replay']['unrestricted']['abstention_gate']['fallback_count']==22,'Unrestricted gate replay')
    result.update(status='step42b_budgeted_fallback_audit_complete',script_sha256=own(),
        source_run_manifest_sha256=RUN,source_lock_manifest_sha256=LOCK,
        source_step41e_manifest_sha256=v.AUDIT,verified_lock_members=len(ld),verified_run_members=len(rd),
        reconstructed_requests=len(x.jobs),exact_summary_replay=True,raw_response_bytes_available=False,
        primary_original_bootstrap=main['contrasts']['M_target_minus_S_target_bridge']['descriptive_bootstrap_outer_95_pct'],
        context_plan_manifest_sha256=m.b.PINS['context_plan'],
        **FLAGS)
    files={'summary.json':enc(result),'query_replay_private.json':enc(rows)}
    pin=m.rv.a.seal(root/OUT,files)
    return dict(result,audit_manifest_sha256=pin)

def selftest():
    # Eight questions in four components, one unresolved M outcome.
    categories=[('abstain','correct'),('correct','wrong'),('abstain','unresolved'),('wrong','correct'),
                ('abstain','wrong'),('correct','correct'),('abstain','correct'),('correct','correct')]
    values={'abstain':[0,0],'wrong':[0,0],'correct':[1,1],'unresolved':[0,1]}
    rows=[]
    for i,(s,m) in enumerate(categories):
        rows.append(dict(episode='E'+str(i//2),q=Q[i%2],scenario='A' if i<4 else 'B',
            budget_caps=[5,20,50],S=s,M=m,S_interval=values[s],M_interval=values[m],
            S_memory_bytes=5,M_memory_bytes=10+i*7,L_memory_bytes=6+i*2,S_note_bytes=1,
            M_image_bytes=6+i*7,L_image_bytes=2+i*2,S_body_bytes=8,M_body_bytes=20+i*9))
    a=analyze(rows);t=a['budget_replay']['unrestricted']
    check(t['abstention_gate']['net_correct_vs_S']==[2,3] and t['abstention_gate']['correct_bounds']==[5,6],'Gate bounds')
    check(t['abstention_gate']['fallback_count']==4 and t['abstention_gate']['hypothetical_request_count']==12,'Call accounting')
    check(a['budget_replay']['0']['abstention_gate']['net_correct_vs_S']==[0,0],'Infeasible M')
    # Independent exhaustive enumeration of matched random policies with
    # the shared unresolved outcome completed both ways.
    brute=[]
    for bit in (0,1):
        gain=[(bit if m=='unresolved' else values[m][0])-values[s][0] for s,m in categories]
        obs=sum(gain[i] for i in (0,2,4,6))
        dist=Counter(sum(gain[i] for i in subset) for subset in combinations(range(8),4))
        check(dist==fixed_hist(gain,4),'Subset multiplicity')
        brute.append(sum(n for g,n in dist.items() if g>=obs)/sum(dist.values()))
    check(t['matched_random']['fraction_random_at_least_as_good_bounds']==[min(brute),max(brute)],'Exhaustive unknown completion')
    # A shared unresolved S outcome omitted by all choices cancels, not two
    # independently completed labels. Empty eligible set must give exact tie.
    check(completion_random(rows,set(),set(),True)['fraction_random_at_least_as_good_bounds']==[1,1],'Empty set')
    return dict(status='step42b_self_test_passed',synthetic_queries=8,exhaustive_subsets_per_completion=70,
        matched_budget_guard=True,shared_unknown_completion=True,strict_abstention_trigger=True,
        logical_cost_accounting=True,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('self-test','audit'))
    p.add_argument('--root',type=Path,default=Path.cwd())
    args=p.parse_args()
    out=selftest() if args.action=='self-test' else audit(args.root.resolve())
    print(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=='__main__':main()
