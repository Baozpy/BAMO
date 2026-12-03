#!/usr/bin/env python3
"""Build the pre-target H7e protocol and decision lock. No target data is read."""
import argparse,hashlib,json,zipfile,csv,io,sys,math
from pathlib import Path
import numpy as np
import evaluate_history_oracle_replay as base

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--cohort-summary',type=Path,required=True)
ap.add_argument('--oracle-archive',type=Path,required=True)
ap.add_argument('--h7d-archive',type=Path,required=True)
ap.add_argument('--output',type=Path,required=True)
args=ap.parse_args(); OUT=args.output
OUT.mkdir(parents=True,exist_ok=True)
assert not any(OUT.iterdir()), 'Use an empty output directory'
sha=lambda x: hashlib.sha256(x).hexdigest()
def canon(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
cohort_raw=args.cohort_summary.read_bytes(); cohort=json.loads(cohort_raw)
archive=args.oracle_archive; h7d=args.h7d_archive
assert sha(archive.read_bytes())=='7bde7623335a44088c3ae362eada0a3f54972cd848f6ff741caf04a9a8966bc4'
assert sha(h7d.read_bytes())=='2522c1136f3ff21df32fc4b43607d5f0e7280934f043f4527e4cbcc8293aa4f2'
assert sha(cohort_raw)=='7f36e4f3ff0f618a96709b87139a397c679e015533d787ce22c817b1e8e1e5bd'
assert sha(Path(base.__file__).read_bytes())=='b838e46322ce5d7eaafd53fde666632ac257381de060c238c6f95900166d3768'
with zipfile.ZipFile(archive) as z, zipfile.ZipFile(h7d) as d:
    mat=json.loads(z.read('audit/observed_matrices.json')); assert sha(canon(mat))=='83232b5514945f1a0794194e05a9f80a3a3d993bc7117fdc82d59f157d19b1da'
    ref=json.loads(d.read('replay/summary.json')); selections=list(csv.DictReader(io.StringIO(d.read('replay/selections.csv').decode())))
    decisions={}
    for e in cohort['selected_episodes']:
        ep=e['episode_alias']; pref=f'pool/{ep}/'; arms=json.loads(z.read(pref+'allocations.json')); probes=json.loads(z.read(pref+'probes.json'))
        ids=[a['arm_id'] for a in arms]; qs=[p['probe_id'] for p in probes]; cost=np.array([a['memory_bytes'] for a in arms]); dom=base.domain(cost)
        R=np.array([[mat[ep][f'{a}_{q}']['reward'] for q in qs] for a in ids]); assert R.size==len(mat[ep]);
        # Primary full proxy robust; nominal mean and pre-query recency baselines.
        full=base.state(R,R,dom)[0]
        rr=[r for r in selections if r['episode']==ep and r['reward_variant']=='answer' and r['method']=='weighted_then_max' and r['batch_size']=='1' and r['seed']=='0']
        rr.sort(key=lambda r:int(r['calls'])); assert [int(r['calls']) for r in rr]==list(range(1,len(rr)+1)); assert len({r['cells'] for r in rr})==len(rr)
        checkpoints={}
        for frac in (.25,.5,.75,1.):
            lim=math.floor(frac*R.size); L=np.zeros_like(R); H=np.ones_like(R); used=rr[:lim]
            for row in used:
                a,q=row['cells'].split('_'); i,j=ids.index(a),qs.index(q);L[i,j]=H[i,j]=R[i,j]
            st=base.state(L,H,dom)[0]
            checkpoints[str(frac)]=dict(calls=len(used),choices=[ids[x[4]] for x in st],gaps=[max(0.,x[5]-x[6]) for x in st],upper=[x[5] for x in st])
        assert max(checkpoints['1.0']['gaps'])<=1e-10
        rounds=[f'r{i:03d}' for i in range(1,e['rounds']+1)]; images=[f'i{i:03d}' for i in range(1,e['images']+1)]
        ranks=[tuple(int(r in a['kept_rounds']) for r in rounds[::-1])+tuple(int(im in a['image_ids']) for im in images[::-1]) for a in arms]
        rows=[]
        for j,(b,f,w,_,a,U,V,*_) in enumerate(full):
            nominal=int(next(i for i in f if R[i].mean()>=R[f].mean(axis=1).max()-1e-10))
            recent=max(map(int,f),key=lambda i:(ranks[i],-i))
            rows.append(dict(budget=b,weight=w,feasible=[ids[i] for i in f],proxy_robust=ids[a],proxy_nominal=ids[nominal],recent_first=ids[recent],proxy_robust_regret=U,wtm={k:dict(arm=v['choices'][j],calls=v['calls'],gap=v['gaps'][j],upper=v['upper'][j]) for k,v in checkpoints.items()}))
        decisions[ep]=dict(episode_id=e['episode_id'],scenario=e['scenario'],matrix_cells=int(R.size),budgets=rows)
    dump(OUT/'h7e_prequery_decisions.json',decisions)
    dump(OUT/'h7d_reference_summary.json',ref)
protocol=dict(protocol='bamo-h7e-target-transfer-v1',status='pre_target_access_protocol',scope='exploratory original-train cohort; no final test; six original episodes fixed; no replacement',cohort_sha256=sha(cohort_raw),split_sha256=cohort['split_lock_sha256'],oracle_archive_sha256=sha(archive.read_bytes()),matrix_sha256=sha(canon(mat)),h7d_archive_sha256=sha(h7d.read_bytes()),decision_lock_sha256=sha((OUT/'h7e_prequery_decisions.json').read_bytes()),reference_summary_sha256=sha((OUT/'h7d_reference_summary.json').read_bytes()),selected_episodes=cohort['selected_episodes'],source_hashes=cohort['source_hashes'],eligibility=dict(session_id='exactly [selected session_id]',clue='nonempty list of round IDs; all in selected session',point_excluded=['AR','KR','CD'],question_image='absent or false/empty',text='nonempty question and answer strings checked only after metadata inventory',selection='all structural candidates in original source order; no cap, no reward-based selection; stable source QA index; zero candidates reported'),semantic_audit=dict(rule='before target inference: validate question, reference and answerability using complete selected session and original images only; reject cross-session, missing/ambiguous reference, unsupported answer, questions requiring external information or query image, unresolved alias mapping; report reasons and all denominators',novelty='compare target answer propositions against all 50 locked proxy probes in same episode; semantically equivalent question/answer proposition excluded from primary novel subset but retained in separately reported overlap diagnostic; ambiguous novelty excluded from primary; no replacements',rubric='two fixed binary content criteria with semantic paraphrases; atomic nested precision implies core identification; yes/no/uncertain; each 0.5; lock before inference; no allocation or reward in judging packet; single model-assisted reviewer, not independent human validation'),answer_model=cohort['policy']['answer_model'],render='reuse exact H7c arm prompt prefix and exact stored low JPEG bytes; replace only evaluation question suffix; alias references normalized using fixed history mapping where unambiguous; no reference or clue in prompt; verify bytes/hashes before each call',budget='same locked 94 arms and actual memory byte breakpoints; weights interval width/Bmax with last breakpoint zero; report terminal separately',inference='all approved target questions x all feasible candidate arms (each arm once per target); no automatic retry; failed or uncertain stays interval, no zero imputation; explicit separate transport recovery only if documented; no new model inference in metadata stage',primary=dict(reward='answer correctness; no evidence gate',population='semantically valid novel targets; equal target weight per eligible episode; report eligible episodes/scenarios and non-novel separately',method='full proxy robust rho=0.5 pre-query fixed choice; exact H6 tie rule cheapest feasible within epsilon',comparators=['proxy nominal mean, cheapest tie','recent-first lexicographic newest retained rounds then newest retained image aliases, cheapest tie','uniform feasible arms exact expected reward, no sampling'],metric='budget-weighted mean target reward difference robust minus recent-first; report all paired comparator differences, target regret against per-target best feasible arm and target mean optimum as distinct hindsight oracles; terminal budget separate',aggregation='mean targets within episode, mean eligible episodes within scenario, equal eligible scenario weights; report all six original episodes including no-target episodes; no seed-level inference'),secondary=dict(prequery_partial='fixed H7d sequential WTM answer trace seed0 at floor(N*f), f=0.25,0.5,0.75,1.0; use last observed state if certified earlier; report actual calls, proxy gaps and target reward; never continue after early certification for this diagnostic',query_aware='lexical text coverage baseline allowed question only, no reference/clue: unique lowercase ASCII alphanumeric query tokens intersect unique retained user+assistant text tokens; maximize count then cheapest feasible; compare separately from pre-query policies',contrast='retrospective LP min_p range(S p - y) for each target and feasible budget, rho in {0,.25,.5,1}; target rewards only post hoc; not a deployable calibrated bound',uncertainty='retain intervals; paired differences use conservative interval arithmetic with exact zero for same chosen arm; no complete-case headline if any target reward unknown; report interval coverage'),calibration='H7f separate protocol; no calibration or test claim from H7e; do not open Step26D')
dump(OUT/'h7e_target_protocol.json',protocol)
print('Locked',len(decisions),'episodes;',sum(len(x['budgets']) for x in decisions.values()),'budgets; protocol',sha((OUT/'h7e_target_protocol.json').read_bytes()))
