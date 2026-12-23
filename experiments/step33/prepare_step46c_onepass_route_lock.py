#!/usr/bin/env python3
"""Step46C: outcome-blind cap2 route, matched-null and exact endpoint lock.
No endpoint inference, no new authoring, no model/network calls. Run at BAMO root.
Replays Step45 writer and Step46 decision; original Step45 gate stays failed.
"""
import argparse
from collections import Counter,defaultdict
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE=Path('results/step33')
DIR=Path('experiments/step33')
LOCK=BASE/'yanami_step46c_onepass_route_lock_v1'
DECISION_PIN='a6065c036b3ec7b4a7f264c148d2092e5d5d10ba2c7fad0257d292a73787d1a4'
REVIEW_PIN='740d2fc7f06f35a5c802a6a943ca1ad89a635e61b65afec29c9b416e71493534'
DESIGN45_PIN='97f51ac6407215447e88dafbb4e47ab3660ffd9978f197320910d10b5041ac5a'
WRITE_LOCK_PIN='d98144cb9b6d06eb3d61a8a5df5a99ee19b81a624cc3856e8623ccd99fe4bc09'
WRITE_RUN_PIN='39d6d3be1e4ea492a2db4ec86d28ad60b4e70f5960e39e7cd86742cd5ad78ba6'
PINS={
'review_step46b_reauthored_panel.py':'19d7ecda71f42d70363120c797a00b53e64180779b6b073aab4fa713cfcf6721',
'run_step45b_onepass_sketch_write.py':'b48e62bbe7249c7b374cab55d27cf39fda9b0f3a7af3b9a0b7e13c44c0954cb8',
'run_step43e_prospective_endpoints.py':'40fbbcd95aed729afc887234bbffb8c69851d7f9462c54f06eb8e463d05250d3',
'audit_step44b_onepass_evidence.py':'0c36d9771081ecf219130450062d0bb72ed6f25fdb05aea8009e5e80df34b8f9',
'audit_step39b_history_routing.py':'9231e5221d599706edd73e57683dd223b7a0b71a667af729d20323bc4702bd6c',
'prepare_step33_yanami_context.py':'6fbe18b9204d6de6d6d72e5cfae2734427111708549b69d7999a4f5bd3721c55',
'prepare_step43a_prospective_design.py':'d4545ec34481af14bbd946167daafca69805115dcaa2c48caa073848660991c7',
'run_step35_semantic_sketch_pilot.py':'721218e560bd886afb96b87d91167bc90fef1d3a72032bcc063fa422126a85a8',
}
VERIFIER_PINS=dict(zip((f'V{i:02d}' for i in range(1,7)),[
'763418f718bd639c184b304541db61da21913b99a35138d9ded6086a1e804453',
'9bb1b0d2f11283d3a594e24a0c95fe7910debeab082549ec565b0a247075d7cb',
'dd0075ca31aecb1e102c8b0a548b9428a0dd17a017e238d3213bee4653a1e2bb',
'3eb40d53d9f98eb1c64919593ea51fd0edf52a966e451c113d567081692d5a6c',
'9865a03fe813cfa15e71d09cfd4c21351ea04cd171585791739afd4cfc8128ec',
'3e22ccea69d93198374425b51e89085044042858309a2cde572ca08660c072e7']))
N,ELIGIBLE,MIN_PAIRS,MAX_ENDPOINTS=150,149,135,596
NULL_DRAWS,NULL_SEED,MIN_ACCEPTED,MC_ALPHA=100000,2026121705,10000,0.01
ROLES=('A','B')
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,source_qa_values_read=0,
    test_qa_read=0,endpoint_outcomes_read=0,old_endpoint_outcomes_read=0,step43_outcome_artifacts_read=0,
    original_results_changed=False,original_labels_changed=False,source_step45_primary_gate_failed=True,
    source_step45_primary_evaluated=False,primary_evaluated=False,primary_positive_evidence=False,
    followup_evaluated=False,followup_positive_evidence=False,method_frozen_for_followup=True,
    inference_authorized=False,endpoint_inference_authorized=False,evaluation_authorized=False,
    independent_replication=False,independent_human_gold=False,prospective_evidence=False,
    calibration_authorized=False,risk_guarantee_claimed=False,context_truncation_certified=False,
    runtime_fit_verified=False,complete_prior_exposure_certified=False)

def need(c,m):
    if not c:raise ValueError(m)
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def module(root,name):
    p=root/DIR/name
    need(p.is_file() and not p.is_symlink(),'Missing pinned script: '+str(p))
    raw=p.read_bytes();need(sha(raw)==PINS[name],'Pinned script SHA mismatch: '+name)
    ns=dict(__name__='pinned_step46c_'+p.stem,__file__=str(p))
    exec(compile(raw,str(p),'exec'),ns)
    return SimpleNamespace(**ns)

def deps(root,full=True):
    v=module(root,'review_step46b_reauthored_panel.py')
    b=module(root,'run_step45b_onepass_sketch_write.py')
    e=module(root,'run_step43e_prospective_endpoints.py')
    support=module(root,'audit_step44b_onepass_evidence.py')
    h=module(root,'audit_step39b_history_routing.py')
    ctx=module(root,'prepare_step33_yanami_context.py')
    if full:
        wm=b.dependencies(root)
        s,d,a,ar,vr=v.deps(root)
    else:
        wm=SimpleNamespace(parent=module(root,'prepare_step43a_prospective_design.py'),
           w=module(root,'run_step35_semantic_sketch_pilot.py'))
        s,d,a,ar,vr=v.deps(root)
    need(wm.parent.TASK==support.TASK and wm.parent.HEADER==support.HEADER==wm.w.HEADER
         and b.DESIGN_PIN==DESIGN45_PIN and v.N==N and v.MAX_ENDPOINTS==MAX_ENDPOINTS,'Frozen method identity')
    # Adapt the *unchanged* Step43E key-free renderer to Step45B identity.
    render=SimpleNamespace(g=wm.parent,b=b,w=wm.w,ctx=ctx)
    if full:
        for k in ('a','diag','renderer'):setattr(render,k,getattr(wm,k))
    return SimpleNamespace(v=v,s=s,d=d,a=a,ar=ar,vr=vr,b=b,wm=wm,e=e,support=support,h=h,ctx=ctx,render=render)

def guard(root):
    need(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    for pat in ('yanami_step45e*','yanami_step45f*','yanami_step45g*','yanami_step45h*','yanami_step45i*',
                'yanami_step46d*','yanami_step46e*','yanami_step46f*'):
        need(not any((root/BASE).glob(pat)),'Downstream artifacts exist; no outcome access')
    for p in (root/BASE).glob('yanami_step46c*'):
        need(p==root/LOCK and p.is_dir() and not p.is_symlink(),'Unexpected Step46C artifact')

def replay_decision(root,m,pin):
    guard(root);v=m.v;a=m.a
    need(pin==DECISION_PIN,'Exact Step46B decision manifest required')
    # Prior guard is pre-route only. Permit this precise lock directory when
    # replaying, still reject all downstream stages. No parent file is changed.
    ns=v.load_sources.__globals__;old=ns['guard']
    try:
        ns['guard']=guard
        src=v.load_sources(root,m.s,m.d,a,m.ar,m.vr,v.DESIGN_PIN,v.AUTHOR_PIN,v.SUBMISSION_PIN)
    finally:ns['guard']=old
    files,refs,_=v.assemble(a,m.vr,src,v.DESIGN_PIN,v.AUTHOR_PIN,v.SUBMISSION_PIN)
    need(a.read_stage(root/v.OUT,REVIEW_PIN)==files,'Exact Step46B review packet replay')
    dec=a.read_stage(root/v.DECISION,pin)
    need(set(dec)=={v.vjson(x) for x in v.VS}|{'pairs_private.json','summary.json'},'Decision members')
    raws={x:dec[v.vjson(x)] for x in v.VS}
    need({x:sha(r) for x,r in raws.items()}==VERIFIER_PINS,'Pinned verifier provenance bytes')
    pairs,report=v.decide(m.d,a,src,refs,raws)
    report.update(script_sha256=PINS['review_step46b_reauthored_panel.py'],parent_script_sha256=v.PARENT_SCRIPT,
       design_manifest_sha256=v.DESIGN_PIN,author_manifest_sha256=v.AUTHOR_PIN,
       author_submission_manifest_sha256=v.SUBMISSION_PIN,review_manifest_sha256=REVIEW_PIN)
    need(dec['pairs_private.json']==enc(pairs) and dec['summary.json']==enc(report),'Exact Step46B decision replay')
    need(report['complete_verified_pairs']==ELIGIBLE and report['eligible_questions']==2*ELIGIBLE
      and report['new_B_item_counts']=={'pass':149,'ambiguous':1}
      and report['excluded_by_episode']=={'R073':{'B':'ambiguous'}}
      and report['reviewer_author_family_relation_counts']=={'different':75,'same':75}
      and report['followup_sample_count_gate_met'] is True and report['source_step45_primary_sample_count_gate_met'] is False
      and report['endpoint_inference_authorized'] is False and report['followup_evaluated'] is False,
      'Actual frozen remedial gate')
    return src,pairs,report

def load_panel(root,m,pin):
    src,pairs,decision=replay_decision(root,m,pin)
    targets,retained,items,images,families=src
    by_ep={t['episode']:(rid,t) for rid,t in targets.items()}
    ws,records,notes,w=m.b.replay_write(root,m.wm,DESIGN45_PIN,WRITE_LOCK_PIN,WRITE_RUN_PIN)
    need(ws['write_attempts']==300 and ws['stored_sketches']==298 and ws['write_status_counts']=={'stored':298,'over_byte_cap':2}
      and ws['cap2_movable_S_M_targets']==296 and ws['exact_cap2_M_fit_targets']==298
      and ws['forced_BASE_note_status_counts']=={'stored':2} and len(w.jobs)==300,'Actual frozen writer result')
    _,r=m.b.tree_reader(root/m.b.DESIGN,DESIGN45_PIN)
    sel=r('selection_private.json');proto=r('protocol.json')
    need(sha(enc(sel))==m.b.SELECT_PIN and set(sel)==set(notes)==set(pairs)==set(by_ep),'Whole panel coverage')
    # Compare all of the parent design protocol bytes retained in Step46A.
    a46=m.a.read_stage(root/m.s.LOCK,m.v.DESIGN_PIN)
    need(a46['step45a_protocol_frozen.json']==enc(proto),'Exact frozen Step45A protocol bytes')
    need(proto['route']['feature_script_sha256']==PINS['audit_step44b_onepass_evidence.py']
      and proto['route']['old_rule']==m.support.RULE and proto['route']['stopwords']==sorted(m.support.STOP)
      and proto['route']['number_normalization']==m.support.NUMS
      and proto['task']==m.wm.parent.TASK and proto['model']==m.wm.parent.MODEL
      and proto['cap']['index']==2 and proto['primary']['cap_index']==2
      and proto['matched_control']['draws']==NULL_DRAWS and proto['matched_control']['seed']==NULL_SEED
      and proto['matched_control']['minimum_accepted_draws']==MIN_ACCEPTED
      and proto['sample_size']['minimum_complete_verified_pairs']==MIN_PAIRS
      and proto['statistics']['bootstrap_draws']==20000 and proto['statistics']['bootstrap_seed']==2026121706
      and proto['evaluation']['generation_upper']==600,'Exact method and statistical constants')
    eligible={e for e,p in pairs.items() if p['eligible']}
    wanted={sel[e]['plan']['source_history_sha256'] for e in eligible}
    need(len(eligible)==len(wanted)==ELIGIBLE,'Distinct complete verified histories')
    hist=m.h.extract(m.h.source(root,'history_inventory','histories_private.json',True),wanted,400)
    writer={(j['episode'],j['role']):j for j in w.jobs}
    need(len(writer)==300,'Unique writer rows')
    panel={};keys={};writer_costs=[]
    # Preserve all 300 original write attempts for later cold accounting.
    for j in sorted(w.jobs,key=lambda q:(q['episode'],q['role'])):
        z=records[j['group']]
        writer_costs.append(dict(episode=j['episode'],role=j['role'],group=j['group'],
            note_status=z['status'],writer_body_bytes=j['serialized_body_bytes'],writer_M_bytes=j['M_bytes'],
            eligible=j['episode'] in eligible,cap2_M_fits=j['history_bytes']+j['M_bytes']<=j['budget_caps'][2]))
    for ep in sorted(eligible):
        x=sel[ep];p=x['plan'];raw=hist[p['source_history_sha256']]
        history,aliases=m.ctx.materialize(raw)
        need(sha(enc(history))==p['history_sha256'] and len(enc(history))==p['history_bytes']
          and list(aliases)==p['history_image_paths'] and len(aliases)==p['q']
          and [{'path':k,'alias':v} for k,v in aliases.items()]==p['alias_map']
          and raw['scenario']==p['scenario'] and raw['sample_id']==p['sample_id'],'Canonical history and alias join')
        pair=pairs[ep]
        need(pair['eligible'] and not pair['exclusions'] and pair['scenario']==p['scenario'] and set(pair['items'])==set(ROLES),'Pair gate')
        ys={}
        for role in ROLES:
            t=x['targets'][role];q=pair['items'][role];j=writer[ep,role];z=records[j['group']]
            need(q['review']['outcome']=='pass' and q['author_status']=='ok'
              and q['correct_position']==t['correct_position'] and q['correct_position'] in ROLES
              and all(q[k]==t[k] for k in ('alias','M_sha256','M_bytes'))
              and all(j[k]==t[k] for k in ('alias','path','L_sha256','M_sha256','L_bytes','M_bytes','raw_sha256','rgb_sha256'))
              and aliases[t['path']]==t['alias'],'Exact target binding')
            img=m.b.verify_body(m.wm,w.bodies[j['group']],j)
            if role=='A':
                need(q==retained[ep] and q['author_id']==t['author_id'],'Original A exact carryforward')
            else:
                rid,bt=by_ep[ep]
                need(q['author_id']==rid and bt['old_author_id']==q['original_author_id']==t['author_id']
                  and bt['correct_position']==t['correct_position'] and images[rid]==img
                  and q['question']==items[rid]['question'] and q['options'][q['correct_position']]==items[rid]['correct'],
                  'New B exact key and pixel join')
            note=notes[ep].get(t['alias'])
            need((z['status']=='stored' and z['text']==note and isinstance(note,str)) or
                 (z['status']!='stored' and note is None),'Preserved writer omission')
            # Route and body builder receives no key, author reason or verifier judgment.
            ys[role]=dict(display={k:q[k] for k in ('alias','question','options')},author_id=q['author_id'],
                          path=t['path'],pixels={'M':img},note=note,note_status=z['status'])
            keys[f'{ep}/{role}']=q['correct_position']
        panel[ep]=dict(plan=p,history=history,aliases=aliases,items=ys)
    return panel,keys,writer_costs,decision,proto

def schedule(m,panel):
    """No expected answer argument or lookup during features or rendering."""
    jobs=[];bodies={};physical={};routes=[]
    for ep,x in sorted(panel.items()):
        p=x['plan'];caps=p['budget_caps'];hb=len(enc(x['history']))
        need(len(caps)==3 and hb==p['history_bytes'] and hb<=caps[0]<caps[1]<caps[2],'Frozen history budgets')
        for role in ROLES:
            y=x['items'][role];qid=f'{ep}/{role}';display=y['display']
            need('expected' not in y and set(display)=={'alias','question','options'},'Display-only route input')
            note=y['note'];img=y['pixels']['M'];alias=display['alias']
            sf=note is not None and hb+len(m.wm.w.block({alias:note}).encode())<=caps[2]
            mf=hb+len(img)<=caps[2]
            base='S' if sf else 'D'
            movable=sf and mf
            feature=None
            if movable:
                feature=m.support.support(note,display['options'])
                need(feature==m.support.support(note,{'A':display['options']['B'],'B':display['options']['A']}),'Frozen option-swap invariance')
            direct='M' if mf else base
            candidate=('S' if feature['exclusive_full_support'] else 'M') if movable else direct
            arms=('S','M') if movable else (direct,)
            by={}
            for arm in arms:
                body,c=m.e.make(m.render,x['history'],x['aliases'],display,note,y['path'],y['pixels'],arm)
                gid=sha(enc(body))
                need(c['memory_bytes']<=caps[2] and c['history_bytes']==hb and
                  c['note_block_bytes']==(len(m.wm.w.block({alias:note}).encode()) if arm=='S' else 0)
                  and c['image_bytes']==(len(img) if arm=='M' else 0),'Exact cap accounting')
                lid=sha(enc(['step46c-route-v1',qid,arm]))
                job=dict(logical_id=lid,query_id=qid,episode=ep,question_role=role,arm=arm,
                    component_id=p['component_id'],scenario=p['scenario'],alias=alias,author_id=y['author_id'],
                    note_status=y['note_status'],effective_arm=arm,budget_caps=caps,
                    budget_fits_zero_based_indices=[i for i,v in enumerate(caps) if c['memory_bytes']<=v],
                    request_sha256=gid,target_M_sha256=sha(img),**c)
                slot=dict(request_sha256=gid,logical_ids=[lid],serialized_body_bytes=c['serialized_body_bytes'],
                    prompt_bytes=c['prompt_bytes'],image_bytes=c['image_bytes'],attachment_hashes=c['attachment_hashes'])
                m.e.verify_body(m.render,slot,body)
                # No cross-query receipt sharing. An exact repeated body is only
                # reusable for same query; S/M have distinct payloads by design.
                if gid in bodies:
                    need(bodies[gid]==body and physical[gid]['query_id']==qid,'Unexpected cross-query alias')
                    physical[gid]['logical_ids'].append(lid)
                else:
                    bodies[gid]=body;physical[gid]=dict(slot,query_id=qid)
                by[arm]=job;jobs.append(job)
            need(len({j['question_sha256'] for j in by.values()})==1,'Identical question in both renderings')
            routes.append(dict(query_id=qid,episode=ep,question_role=role,scenario=p['scenario'],
                cap2_bytes=caps[2],S_feasible=sf,M_feasible=mf,base=base,movable=movable,
                feature=feature,candidate=candidate,direct=direct,note_status=y['note_status'],
                endpoints={arm:{k:j[k] for k in ('request_sha256','logical_id','memory_bytes','serialized_body_bytes','prompt_bytes')} for arm,j in by.items()}))
    order=sorted(physical.values(),key=lambda j:(sha(enc(['step46c-order-v1',j['request_sha256']])),j['request_sha256']))
    need(len(routes)==2*len(panel) and len({r['query_id'] for r in routes})==len(routes)
      and len(jobs)==len(routes)+sum(r['movable'] for r in routes)
      and len({j['logical_id'] for j in jobs})==len(jobs),'Query and endpoint coverage')
    return SimpleNamespace(routes=routes,jobs=jobs,physical=order,bodies=bodies)

def conditional_null(routes,draws=NULL_DRAWS,seed=NULL_SEED):
    """One fixed random stream. Integer total request byte ceiling, no scores."""
    need(draws>0,'Draw count')
    routes=sorted(routes,key=lambda r:(r['episode'],r['question_role']))
    ids={r['query_id']:i for i,r in enumerate(routes)}
    need(len(ids)==len(routes),'Unique query')
    pools=defaultdict(list);deltas={};selected=set()
    direct_bytes=0;candidate_bytes=0
    for i,r in enumerate(routes):
        ep=r['endpoints'];d=r['direct'];c=r['candidate']
        direct_bytes+=ep[d]['serialized_body_bytes'];candidate_bytes+=ep[c]['serialized_body_bytes']
        if r['movable']:
            need(d=='M' and c in ('S','M') and set(ep)=={'S','M'},'Movable S/M')
            pools[r['scenario']].append(i)
            deltas[i]=ep['S']['serialized_body_bytes']-ep['M']['serialized_body_bytes']
            if c=='S':selected.add(i)
        else:need(c==d and set(ep)=={d},'Fixed candidate/direct')
    groups=[(s,tuple(ps),sum(i in selected for i in ps)) for s,ps in sorted(pools.items())]
    need(candidate_bytes==direct_bytes+sum(deltas[i] for i in selected),'Exact candidate ceiling')
    rng=random.Random(seed);accepted=0;counts=[0]*len(routes);digest=hashlib.sha256()
    for _ in range(draws):
        drawn=[i for _,pool,k in groups for i in rng.sample(pool,k)]
        cost=direct_bytes+sum(deltas[i] for i in drawn)
        if cost<=candidate_bytes:
            accepted+=1
            for i in drawn:counts[i]+=1
            digest.update(enc(drawn)+b'\n')
    need(all(sum(counts[i] for i in pool)==k*accepted for _,pool,k in groups),'Exact accepted stratum quotas')
    eps=math.sqrt(math.log(2*max(len(deltas),1)/MC_ALPHA)/(2*accepted)) if accepted else None
    return dict(draws=draws,seed=seed,accepted_draws=accepted,acceptance_fraction=accepted/draws,
        minimum_accepted_draws=MIN_ACCEPTED,conditional_draw_gate_met=accepted>=MIN_ACCEPTED,
        movable_queries=len(deltas),mc_alpha=MC_ALPHA,mc_allowance=eps,
        candidate_query_body_bytes=candidate_bytes,direct_query_body_bytes=direct_bytes,
        accepted_draw_order_sha256=digest.hexdigest(),
        python_version=list(sys.version_info[:3]),
        stratum_rows=[dict(scenario=s,movable_count=len(pool),candidate_voluntary_S=k,
            query_ids=[routes[i]['query_id'] for i in pool],exact_count_matched_S_probability=k/len(pool),
            subset_count=str(math.comb(len(pool),k))) for s,pool,k in groups],
        accepted_S_selection_counts={r['query_id']:counts[i] for i,r in enumerate(routes) if r['movable']},
        conditional_rule='Sample uniformly without replacement per sorted scenario and sorted episode/role. Accept iff all logical query body bytes <= exact candidate total. Fixed routes identical. No endpoint scores.')

def assemble(m,panel,keys,writer_costs,decision,proto,dp):
    x=schedule(m,panel)
    need(set(keys)=={r['query_id'] for r in x.routes} and all(k in ROLES for k in keys.values()),'Isolated private key coverage')
    # Key table is attached only AFTER routes and requests are constructed.
    null=conditional_null(x.routes)
    counts=Counter(r['candidate'] for r in x.routes);direct=Counter(r['direct'] for r in x.routes)
    statuses=Counter(r['note_status'] for r in x.routes)
    n=len(panel);cap=len(x.physical)
    need(cap<=MAX_ENDPOINTS,'Frozen generation ceiling')
    need(len(writer_costs)==300 and sum(w['writer_body_bytes'] for w in writer_costs)==16948416,'Original all-target cold writer ledger')
    need(len(x.routes)==2*n and n==decision['complete_verified_pairs'],'Complete pair count')
    report=dict(status='step46c_onepass_routes_and_endpoints_locked_no_inference',
      script_sha256=own(),decision_manifest_sha256=dp,review_manifest_sha256=REVIEW_PIN,
      step45_design_manifest_sha256=DESIGN45_PIN,write_lock_manifest_sha256=WRITE_LOCK_PIN,write_run_manifest_sha256=WRITE_RUN_PIN,
      locked_components=N,complete_verified_pairs=n,excluded_pairs=N-n,
      excluded_by_episode=decision['excluded_by_episode'],by_scenario=decision['by_scenario'],
      eligible_questions=len(x.routes),cap_index=2,primary_minimum_complete_pairs=MIN_PAIRS,
      followup_sample_count_gate_met=n>=MIN_PAIRS,source_step45_primary_sample_count_gate_met=False,
      movable_queries=null['movable_queries'],fixed_queries=len(x.routes)-null['movable_queries'],
      S_feasible_queries=sum(r['S_feasible'] for r in x.routes),M_feasible_queries=sum(r['M_feasible'] for r in x.routes),
      note_status_counts=dict(statuses),candidate_routes=dict(counts),direct_routes=dict(direct),
      candidate_voluntary_S=sum(r['movable'] and r['candidate']=='S' for r in x.routes),
      exact_conditional_null_draws=null['draws'],conditional_null_seed=null['seed'],accepted_conditional_draws=null['accepted_draws'],
      minimum_accepted_conditional_draws=MIN_ACCEPTED,conditional_draw_gate_met=null['conditional_draw_gate_met'],
      acceptance_fraction=null['acceptance_fraction'],mc_allowance=null['mc_allowance'],
      scenario_matched_counts=[{k:v for k,v in g.items() if k!='query_ids'} for g in null['stratum_rows']],
      query_body_bytes_candidate=null['candidate_query_body_bytes'],query_body_bytes_direct=null['direct_query_body_bytes'],
      warm_query_body_byte_saving_ratio=1-null['candidate_query_body_bytes']/null['direct_query_body_bytes'],
      original_all_target_writer_attempts=300,original_all_target_writer_body_bytes=16948416,
      direct_cold_required_writer_attempts=sum(r['direct']!='M' for r in x.routes),
      generation_logical_slots=len(x.jobs),unique_requests=cap,generation_authorization_required=cap,
      judge_authorization_required=0,maximum_generation_ceiling=MAX_ENDPOINTS,
      all_scheduled_requests_fit_cap2=True,private_answer_key_separate=True,option_swap_invariant=True,
      per_query_routes_locked=True,endpoint_requests_locked=True,
      matched_null_locked_before_endpoint_outcomes=True,model_identity=m.wm.parent.MODEL,
      history_values_decoded=n,sketch_values_replayed_from_original_writer=298,
      reviewer_author_family_relation_counts=decision['reviewer_author_family_relation_counts'],**FLAGS)
    protocol=dict(version='step46c_remedial_onepass_high_cap_v1',script_sha256=own(),source_scripts=PINS,
       source_decision_manifest_sha256=dp,source_review_manifest_sha256=REVIEW_PIN,
       original_step45a_protocol_sha256=sha(enc(proto)),original_step45_design_manifest_sha256=DESIGN45_PIN,
       original_writer_lock_manifest_sha256=WRITE_LOCK_PIN,original_writer_run_manifest_sha256=WRITE_RUN_PIN,
       scope='Outcome-blind remedial follow-up on same 150 components; 149 verified pairs, no original primary or independent replication claim.',
       frozen_method={k:proto[k] for k in ('route','cap','evaluation','matched_control','primary','statistics','costs')},
       endpoint_order='Salted physical request hash; no response-dependent scheduling. Exact D/S/M request hashes locked, no above-cap endpoint.',
       key_contract='Answer keys separately sealed and not passed to router, null sampler, renderer, or live body. No lexical answer selection.',
       authorization='This stage is lock-only. No inference or evaluation is authorized. Separate manifest and explicit cap required for later execution. Insufficient conditional draws cannot be repaired by resampling.')
    files={'protocol.json':enc(protocol),'step45a_protocol_frozen.json':enc(proto),
       'routes_private.json':enc(x.routes),'jobs_private.json':enc(x.jobs),
       'physical_schedule_private.json':enc(x.physical),'answer_keys_private.json':enc(keys),
       'matched_null_private.json':enc(null),'writer_cost_bindings_private.json':enc(writer_costs),
       'summary.json':enc(report)}
    x.files=files;x.info=report;x.null=null;x.keys=keys
    return x

def prepare(root,m,pin):
    guard(root)
    panel,keys,writer,decision,proto=load_panel(root,m,pin)
    x=assemble(m,panel,keys,writer,decision,proto,pin)
    need(len(panel)==ELIGIBLE and len(x.routes)==298 and 592<=len(x.physical)<=594,'Actual 149 pair schedule bound')
    return x

def lock(root,m,pin):
    x=prepare(root,m,pin)
    return dict(x.info,route_lock_manifest_sha256=m.a.seal(root/LOCK,x.files))

def check_lock(root,m,pin,lock_pin):
    x=prepare(root,m,pin)
    need(m.a.read_stage(root/LOCK,lock_pin)==x.files,'Exact route/request/random lock replay')
    return x

def self_test(m):
    from PIL import Image
    def rejected(f):
        try:f()
        except ValueError:return
        raise AssertionError('Expected rejection')
    panel={};keys={};scenarios=['alpha','beta','gamma','delta']
    # Include ordinary movable arms, missing note fallback, M infeasible
    # forced S and forced D, all using the pinned renderer and feature code.
    for i in range(8):
        ep=f'Q{i:03d}';paths=[ep+'/a.png',ep+'/b.png']
        raw=dict(history_image_paths=paths,unique_history_images=2,image_occurrences=2,
           turns=[dict(turn=0,role='user',parts=[dict(type='text',text=f'Fixture {i}.'),
                 *[dict(type='image',path=p,source_image_index=j+5) for j,p in enumerate(paths)]]),
                 dict(turn=0,role='assistant',parts=[dict(type='text',text='Recorded.')])])
        h,al=m.ctx.materialize(raw);hb=len(enc(h));ys={}
        for j,(role,p) in enumerate(zip(ROLES,paths)):
            buf=io.BytesIO();Image.new('RGB',(32,32),(i*30,j*180,i*20+j*5)).save(buf,format='JPEG')
            im=buf.getvalue()
            # Fixture 6/7 use a smaller high cap than JPEG, but larger than note.
            note=None if (i in (5,7) and j==1) else ('red square' if j==0 else 'unspecified')
            ys[role]=dict(display=dict(alias=al[p],question='Which color?',options={'A':'red','B':'blue'}),
                author_id=ep+role,path=p,pixels={'M':im},note=note,
                note_status='over_byte_cap' if note is None else 'stored')
            keys[f'{ep}/{role}']=role
        caps=[hb+1,hb+100,hb+400] if i>=6 else [hb+1,hb+100,hb+10000]
        panel[ep]=dict(plan=dict(history_bytes=hb,budget_caps=caps,component_id=ep,scenario=scenarios[i%4]),
                      history=h,aliases=al,items=ys)
    x=schedule(m,panel)
    need(len(x.routes)==16 and len(x.jobs)==27,'Fixture coverage')
    need(Counter(r['direct'] for r in x.routes)=={'M':12,'S':3,'D':1},'Fixed fallbacks')
    need(all(r['candidate']=='S' for r in x.routes if r['movable'] and r['question_role']=='A'),'Exclusive support routing')
    need(all(r['candidate']=='M' for r in x.routes if r['movable'] and r['question_role']=='B'),'No support routing')
    need(schedule(m,dict(reversed(list(panel.items())))).routes==x.routes,'Order invariant')
    bad=copy.deepcopy(panel);bad['Q000']['items']['A']['expected']='A'
    rejected(lambda:schedule(m,bad))
    # Exhaustive tiny fixed-count example, one permissible lower-cost subset.
    rr=[dict(query_id=f'Q{i}/A',episode=f'Q{i}',question_role='A',scenario='x',movable=True,
             candidate='S' if i==0 else 'M',direct='M',
             endpoints={'S':{'serialized_body_bytes':v},'M':{'serialized_body_bytes':100}})
        for i,v in enumerate((10,20,30))]
    z=conditional_null(rr,10000,30)
    need(3200<z['accepted_draws']<3500 and z['accepted_S_selection_counts']=={'Q0/A':z['accepted_draws'],'Q1/A':0,'Q2/A':0},'Known conditional null')
    need(z==conditional_null(rr,10000,30),'Exact null replay')
    good=conditional_null(rr,100000,NULL_SEED)
    need(good['conditional_draw_gate_met'] and 0<good['mc_allowance']<0.02,'Frozen draw and MC bound')
    # Mock full sealing path with real renderer and actual random sampler.
    writer=[dict(episode='mock',role='A',group=str(i),writer_body_bytes=56500 if i<299 else 54916,
        writer_M_bytes=0,note_status='stored',eligible=True,cap2_M_fits=True) for i in range(300)]
    need(sum(v['writer_body_bytes'] for v in writer)==16948416,'Mock writer ledger')
    decision=dict(complete_verified_pairs=8,excluded_by_episode={},by_scenario={},reviewer_author_family_relation_counts={})
    proto={k:{} for k in ('route','cap','evaluation','matched_control','primary','statistics','costs')}
    a=assemble(m,panel,keys,writer,decision,proto,'mock')
    changed={q:('B' if k=='A' else 'A') for q,k in keys.items()}
    b=assemble(m,panel,changed,writer,decision,proto,'mock')
    need(a.routes==b.routes and a.bodies==b.bodies and a.null==b.null and
        a.files['answer_keys_private.json']!=b.files['answer_keys_private.json'],'Private key invariance')
    with TemporaryDirectory() as td:
        p=Path(td)/'lock';pin=m.a.seal(p,a.files)
        need(m.a.read_stage(p,pin)==a.files and m.a.seal(p,a.files)==pin,'Mock exact seal replay')
        rejected(lambda:m.a.seal(p,b.files))
    return dict(status='step46c_route_lock_self_test_passed',synthetic_components=8,synthetic_queries=16,
      synthetic_endpoint_slots=len(x.jobs),actual_pinned_renderer=True,actual_pinned_support=True,
      fixed_S_D_M_fallbacks=True,private_key_isolation=True,option_swap_invariance=True,
      exact_request_bytes=True,known_conditional_null=True,deterministic_100000_draws=True,
      frozen_MC_allowance=True,manifest_replay=True,overwrite_guard=True,**FLAGS)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('self-test','lock','replay'))
    p.add_argument('--decision-manifest');p.add_argument('--route-lock-manifest');x=p.parse_args()
    root=Path.cwd();m=deps(root,full=x.action!='self-test')
    if x.action=='self-test':r=self_test(m)
    else:
        need(x.decision_manifest==DECISION_PIN,'Explicit pinned decision manifest required')
        if x.action=='lock':r=lock(root,m,x.decision_manifest)
        else:
            need(x.route_lock_manifest is not None,'Route lock manifest required')
            y=check_lock(root,m,x.decision_manifest,x.route_lock_manifest);r=dict(y.info,route_lock_manifest_sha256=x.route_lock_manifest)
    print(json.dumps(r,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
