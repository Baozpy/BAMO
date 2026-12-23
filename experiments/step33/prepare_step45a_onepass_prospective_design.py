#!/usr/bin/env python3
"""BAMO Step45A: metadata-only freeze of HIGH-cap one-pass route validation.
All remaining 150 component representatives; no new image/history/QA decoding,
model calls, author/export, score access to Step43, or mutation of old outputs.
Run from BAMO root with HF_HUB_OFFLINE=1.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE=Path("results/step33")
OUT=BASE/"yanami_step45a_onepass_prospective_design_v1"
OLD_DESIGN="yanami_step43a_prospective_design_v1"
OLD_PIN="c39700c6119ded7f550addeed9aa7ded5d340de5d1c05ce890bdf6cff91884ef"
OLD_SELECTION="d4c9e3d9cc7f4db9b27dffa42b6524fc00e530ad6be81a7a0319feda2fa6172d"
DEV_AUDIT="yanami_step44c_onepass_cost_frontier_v1"
DEV_PIN="2562cf1916e8a915ae2307cfeb290a359cf276f9c4b2c17b01ce34cd216fd615"
DEV_ROUTE_LOCK="6472d414c0c965ae2900c5dfd72450a91cd069dfb5c8e3cdc9f4ddab20b1e4ff"
DEV_ROUTE_AUDIT="538cebbc721889e61e99dd39a14a828be16567f109318a8b24eacc02fa83e817"
A_SCRIPT="d4545ec34481af14bbd946167daafca69805115dcaa2c48caa073848660991c7"
B_SCRIPT="0c36d9771081ecf219130450062d0bb72ed6f25fdb05aea8009e5e80df34b8f9"
C_SCRIPT="b0057094e73b6333b383181dc5a697b8c933dfe026be24c74856958fe37b8e5d"
U_SCRIPT="7a58dbfd1abdae6365e849d28f25a7d975ce7d6b548084af1086117a07b206c0"
SCRIPTS={
    "prepare_step43a_prospective_design.py":A_SCRIPT,
    "audit_step44b_onepass_evidence.py":B_SCRIPT,
    "audit_step44c_onepass_cost_frontier.py":C_SCRIPT,
    "audit_step44a_cost_accounting.py":U_SCRIPT,
    "run_step43b_prospective_sketch_write.py":"9287cf16bbcb6eb436b19aa04e182b61d248e484b03a9e84d593d4cf8f93fbcd",
    "prepare_step43c_visual_authoring.py":"60dc7235ff1fd7b382f955b853f05be1bac287162bb4c857fe66ee3e3ea6ef4c",
    "review_step43d_prospective_visual.py":"0f03edbec85d67c123aa5f163764b6ed9cf6ed7b1c3c340983d16300a2de1ed8",
    "run_step43e_prospective_endpoints.py":"40fbbcd95aed729afc887234bbffb8c69851d7f9462c54f06eb8e463d05250d3",
}
N=150
BATCH=25
MIN_PAIRS=135
SEED="BAMO-STEP45A-ONEPASS-HIGH-CAP-V1-20261217"
NULL_DRAWS=100000
NULL_SEED=2026121705
MIN_ACCEPTED=10000
MC_ALPHA=0.01
BOOT_DRAWS=20000
BOOT_SEED=2026121706
ROLES=("A","B")
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,
    source_qa_values_read=0,test_qa_read=0,step43_outcome_artifacts_read=0,
    new_authored_questions_read=0,new_answer_keys_read=0,new_pool_histories_decoded=0,
    image_pixels_decoded=0,sketch_values_read=0,original_results_changed=False,
    inference_authorized=False,write_authorized=False,author_export_authorized=False,
    evaluation_authorized=False,complete_prior_exposure_certified=False,
    independent_human_gold=False,prospective_evidence=False,primary_evaluated=False,
    primary_positive_evidence=False,calibration_authorized=False,risk_guarantee_claimed=False,
    context_truncation_certified=False,runtime_fit_verified=False)

def need(c,m):
    if not c:raise ValueError(m)
def pack(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(b):return sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def ranked(*v):return sha(pack([SEED,*v]))
def checked(p,h):
    need(p.is_file() and not p.is_symlink(),"Missing or unsafe "+str(p))
    b=p.read_bytes();need(sha(b)==h,"SHA mismatch "+str(p));return b
def load(directory,name):
    p=directory/name
    ns={"__name__":"step45a_pinned","__file__":str(p)}
    exec(compile(checked(p,SCRIPTS[name]),str(p),"exec"),ns)
    return SimpleNamespace(**ns)

def protocol(a,b):
    # Frozen old support rule via pinned source. Keep same feature semantics.
    need(b.COMPARISONS==((0,"L"),(2,"M")) and a.HEADER==b.HEADER and a.TASK==b.TASK,
         "Prior route/render identity")
    return dict(
        design_version="step45a_onepass_high_cap_prospective_v1",seed=SEED,
        scope="New prospective targeted-image visual question panel carved from the remaining metadata representatives. Step43A metadata is used to exclude its entire 100-component set; Step43 outcomes, authored questions, keys, and note content are not opened. Only known-target, two-option visual grounding for this model/renderer; not official test QA, not open-ended retrieval or general memory benchmark.",
        sample_size=dict(components=N,targets=N*2,minimum_complete_verified_pairs=MIN_PAIRS,
            selection="Use ALL 150 remaining eligible 1-per-component representatives. No sampling on outcomes. Pair identity and role assignment salted by Step45A seed; no component or target replacement. Operational cohort size, not power calculation."),
        overlap="Replay exact prior 120-plan exclusion and all 100 Step43A selected component exclusions. Recheck whole-directory raw/RGB/text component ownership and encoded cross-level L/M hash exclusion across all plans. Metadata provenance does not certify all prior exposure or semantic independence.",
        pair_and_batches="For each component rank all alias payloads by salted hash; take first pair with distinct L and M hashes; assign A/B role by salted hash. Order components for R001...R150. Separate A/B author batches of 25, balanced correct-option positions globally within each role (per-batch offset alternates). No author receives pair ID, sketch, history, candidate output or expected distribution.",
        writer=dict(prompt=a.WRITER,header=a.HEADER,description_UTF8_cap=512,
            model=a.MODEL,input="one target M JPEG only, no question, choices, key, alias or history",
            writes_upper=2*N,failure="No retry; empty, failed or >512 UTF8 byte description omitted. Write all 300 locked target images before author outputs are ingested or visible to writer. Never replace notes or targets."),
        authoring="Same pinned image-only Step43C/Step41A rules and question schema, new roles and fresh isolated author batches. One short visually unambiguous English question, exactly one true and one plausible false option, target M image only. Actual model-assisted provenance; no source QA.",
        verification="Same pinned blind Step43D/Step41C visual-only rules. Fresh isolated verifier packets, separate from author contexts; no true key or rationale or Sketch sent. Keep only complete pairs agreeing with original authored keys and unambiguous visual evidence. No rewriting or replacement, report all attrition by reason/scenario. Model-assisted provenance, not independent human gold.",
        representations=dict(D="Original canonical full historical text, no sketch or pixel",
            S="D plus exactly one stored target note, old Step35 block",M="D plus exact target M JPEG"),
        task=a.TASK,model=a.MODEL,
        cap=dict(index=2,rule="Per-query original Step33 largest memory-byte cap; exact history UTF8 + note block UTF8 or decoded JPEG bytes. D always feasible. No endpoint above cap is needed."),
        route=dict(name="onepass_exclusive_support_else_M",feature_script_sha256=B_SCRIPT,
            old_rule=b.RULE,stopwords=sorted(b.STOP),number_normalization=b.NUMS,
            normalization="NFKC casefold; ASCII letter or digit runs; sets; no stemming/synonyms",
            feature_function="Call pinned Step44B support(note, options) exactly; do not pass answer key, verifier decision, source QA, endpoint response or score; check A/B option swap invariance. No direct lexical answer.",
            missing_note="BASE=S only if stored valid note exists and exact S memory fits cap, else D. If M fits and BASE=S, select S iff exclusive_full_support, else M. If M fits and BASE=D select M. If M infeasible choose BASE.",
            control="direct_M_else_BASE: use M iff M fits, otherwise identical BASE",
            one_request=True,
            scope="Known target alias; routing between representations, not target retrieval or prewrite selection."),
        evaluation=dict(endpoint_lock_before_calls=True,
            schedule="For each complete verified question: if both S and M feasible, materialize both exact endpoint requests (S and M) for replay; if M feasible but BASE=D, evaluate only M; if M infeasible, evaluate only BASE. No unneeded L/D/full-history pixel arms, no above-cap requests.",
            binding="Same historical text renderer, same task suffix and options for compared endpoints, exact stored note or exact M image. Key never in request. Seal route, request hashes, exact bytes, and conditional random control inclusion counts BEFORE evaluating any answer. Exact shared request aliases reuse receipt; no cross-question score reuse.",
            scoring="Exact stripped A/B correct=1 or 0; exact UNKNOWN=0; malformed, failed, interrupted or missing receipt=[0,1]. No retry. Preserve all locked slots, no exclusion by output.",
            generation_upper=4*N,judge_upper=0,official_qa_upper=0),
        matched_control=dict(
            population="Movable verified queries where M fits AND BASE=S. All other routes fixed to candidate/direct agreement (forced S/D when M infeasible; M when no feasible S).",
            strata="scenario only, exactly as Step44B/44C. Within each scenario fix voluntary S count equal to candidate count, uniformly sample without replacement from movable queries; choices independent across scenarios. Draws may repeat policies.",
            byte_ceiling="Keep only draws whose sum of all verified query serialized body bytes <= candidate total; use exact byte lengths and include forced routes. Same query and image eligibility. Compare to uniform conditional null (not exact equal bytes).",
            draws=NULL_DRAWS,seed=NULL_SEED,rng="Python random.Random; sorted scenario names, query IDs sorted by episode and role; random.sample on each immutable stratum list per draw",
            minimum_accepted_draws=MIN_ACCEPTED,
            output_before_inference="Seal deterministic accepted count and per-query S selection counts, group sizes, candidate counts and exact body byte ceiling. No endpoint outcomes read to build null. Do not rerun with alternate seeds or change criteria if acceptance insufficient.",
            expectation="For movable question i, p_i = prelocked accepted draws selecting S / total accepted. Expected correctness = p_i * score(S) + (1-p_i)*score(M); for fixed routes identical to candidate. Compute paired candidate-minus-expected-null via net coefficients over physical scores; shared unknowns cancel, unshared remain bounded.",
            mc_allowance="Conditional draws are iid given accepted count. For K movable queries and A accepted draws, epsilon=sqrt(log(2*max(K,1)/0.01)/(2*A)); union-bound Hoeffding error on marginal probabilities. Conservatively widen lower/upper per-component mean gap by epsilon for primary inference. This handles MC approximation, not sampling population uncertainty."),
        primary=dict(
            cap_index=2,candidate="onepass_exclusive_support_else_M",accuracy_comparator="scenario-count and at-most-candidate-query-body-byte conditional matched random expectation",
            cost_comparator="direct_M_else_BASE",
            estimands="Equal-weight component mean (two questions): paired candidate accuracy minus conditional matched random expected accuracy; query serialized body byte saving ratio 1 - sum(candidate query bytes)/sum(direct query bytes). Accuracy comparator and cost comparator differ by design.",
            criterion="Declare positive prospective ROUTING evidence only if >=135 complete verified pairs, >=10000 accepted conditional draws, lower outer 95% paired component-bootstrap accuracy gap minus frozen MC allowance strictly >0, AND lower percentile 95% paired component-bootstrap query-body-byte saving vs direct M strictly >0. All conditions conjunctive. If any fails, no positive primary result; no substitute primary. Direct accuracy gap is mandatory separate outcome; no claim of direct M noninferiority, superiority, or all-cost dominance.",
            missing_pair_sensitivity="Report identification bounds over all 150 locked components by extending missing-pair mean differences to [-1,1]; no costs imputed for absent questions. Report both contrasts and exclusion reason/scenario. Missing pairs do not silently disappear."),
        statistics=dict(
            bootstrap_draws=BOOT_DRAWS,bootstrap_seed=BOOT_SEED,unit="complete verified component with both questions",
            method="Sorted component IDs, Python Random(seed), sample n components with replacement per draw, same indices for all estimands. Paired lower and upper mean gap bounds computed using shared-score cancellation; report percentile outer envelope at 2.5/97.5 via linear interpolation. Fixed null inclusion probabilities on the locked verified panel, not reconditioned after resampling. Widen matched-random interval by MC allowance. Byte saving via ratio of resampled query byte totals. Approximate descriptive bootstrap, not certified finite-sample inference.",
            direct_contrast="Report exact paired candidate-minus-direct-M accuracy identification bounds and approximate outer component-bootstrap interval; no noninferiority threshold chosen or claim. Report all direct errors fixed/lost where known.",
            secondary="Exact count-matched expected accuracy and descriptive conditional random ranks; fixed-route query receipt sums, prompt/eval counts, selected representation counts and missing note rates. No low-cap or alternative policy claim, no refit or predictor training."),
        costs=dict(
            query="One logical query request per question in deployment replay. Charge canonical full history UTF8 + exact note or actual decoded JPEG bytes for per-request cap; separately charge exact serialized request body bytes. Receipt sums are counterfactual accounting, not live policy time or runtime memory.",
            warm="Assume all necessary target sketches already written for both policies; exclude upfront writes, report query cost/accuracy.",
            cold="Candidate charges actual all 300 target writer attempts (including writer/author/verifier failures); direct control charges writer attempts for complete verified target tasks with M infeasible, whether stored successfully or not, using actual receipts. Distinguish actual diagnostic writer cost from optimistic known-target control. Separately report like-for-like complete verified target-only cost sensitivity. No imputed query costs for excluded pairs.",
            amortization="Report full verified-panel fixed-pass repeat horizons [1,2,5,10,20,25,35,50,100], and strict sustained break-even for bytes, attempts, prompt eval count and historical receipt time. Assume stationary same panel with reused notes and additive costs. No actual online timing, retained storage, context fit or all-cost dominance claim."),
        authorization="Metadata lock only; writer, author export, verifier export and endpoint generation each require new manifest bindings and separate explicit authorization."
    )

def pick_remaining(eligible,n=N,batch=BATCH):
    need(len(eligible)==n and n%batch==0 and n%2==0,"Exact remainder count")
    ranked_rows=sorted(eligible,key=lambda z:(ranked("episode",z[0]["component_id"]),z[0]["component_id"]))
    result={}
    for i,(p,items) in enumerate(ranked_rows,1):
        ep=f"R{i:03d}";result[ep]=dict(episode=ep,plan=p,targets={r:dict(t) for r,t in items.items()})
    need(len({x["plan"]["component_id"] for x in result.values()})==n,"Unique components")
    for role in ROLES:
        es=sorted(result,key=lambda e:(ranked("author-order",role,e,result[e]["plan"]["component_id"]),e))
        for i,e in enumerate(es):
            cid=result[e]["plan"]["component_id"];t=result[e]["targets"][role]
            t.update(author_batch=role+str(i//batch+1).zfill(2),author_position=i%batch,
                author_id=ranked("author",role,cid,t["M_sha256"])[:24],
                correct_position="A" if i%2==0 else "B")
    flat=[t for x in result.values() for t in x["targets"].values()]
    for k in ("path","M_sha256","L_sha256","raw_sha256","rgb_sha256","author_id"):
        need(len({v[k] for v in flat})==2*n,"Distinct target "+k)
    expected={r+str(i+1).zfill(2):batch for r in ROLES for i in range(n//batch)}
    need(Counter(t["author_batch"] for t in flat)==expected,"Batch coverage")
    need(Counter(t["correct_position"] for t in flat)=={"A":n,"B":n},"Option key balance")
    for r in ROLES:
        need(Counter(x["targets"][r]["correct_position"] for x in result.values())=={"A":n//2,"B":n//2},"Role key balance")
    return result

def old_partition(a,u,root):
    fs,rd=u.read_tree(root/BASE/OLD_DESIGN,OLD_PIN)
    need(set(fs)=={"summary.json","protocol.json","selection_private.json","strata.json","candidate_disposition_private.json"},"Step43A members")
    old=rd("summary.json");sel=rd("selection_private.json");disp=rd("candidate_disposition_private.json")
    need(old["script_sha256"]==A_SCRIPT and old["selected_components"]==100 and
         old["remaining_unselected_candidates"]==150 and old["excluded_metadata_components"]==0 and
         old["selection_sha256"]==OLD_SELECTION==sha(pack(sel)),"Step43A design metadata identity")
    # Recompute original 120 plans and Step43A selected cohort without
    # reopening Step43B-E results, authored questions, keys, or notes.
    for rel,h in a.SCRIPTS.items():checked(root/rel,h)
    w=a.load39(root);pool,shared,attempts,pins=w.read_inputs(root)
    need(len(pool)==250 and shared==0 and attempts==100,"Old residual scope")
    cap=a.reader(root,a.CAPACITY,a.PINS[a.CAPACITY]);summary=cap("summary.json")
    audit,detail=w.capacity(pool)
    need(all(summary[k]==v for k,v in audit.items()) and detail==cap("strata.json") and summary["source_manifests"]==pins,
         "Replay Step39A capacity")
    plans=a.reader(root,a.CONTEXT,a.PINS[a.CONTEXT])("context_plans_private.json")
    h=a.reader(root,a.HISTORY,a.PINS[a.HISTORY]);fp=h("media_fingerprints_private.json")
    comps=h("components_private.json");cands=h("candidates_private.json")
    need((len(plans),len(fp),len(comps),len(cands))==(377,1883,396,377),"Inventory counts")
    comp_index,stats=a.inventory_graph(comps,fp,cands,plans)
    reps=w.representatives(plans);prior={r["component_id"] for r in reps[:120]}
    need(len(reps)==370 and len(prior)==120 and reps[120:]==pool,"Prior preflight exclusion")
    eligible,excluded,overlap,cross=a.candidates_from(pool,plans,fp,prior)
    need(len(eligible)==250 and not excluded and overlap==cross==0,"Prior candidate eligibility")
    original,replay_strata=a.choose(eligible)
    need(original==sel and replay_strata==rd("strata.json"),"Exact prior metadata selection replay")
    old_ids={x["plan"]["component_id"] for x in sel.values()}
    need(len(old_ids)==100 and not old_ids&prior,"Prior selected identities")
    want=[dict(component_id=r["component_id"],scenario=r["scenario"],sample_id=r["sample_id"],
               status="selected" if r["component_id"] in old_ids else "unselected")
          for r in sorted(pool,key=lambda r:r["component_id"])]
    need(want==disp,"Prior candidate dispositions")
    remaining=[r for r in pool if r["component_id"] not in old_ids]
    need(len(remaining)==N and not {r["component_id"] for r in remaining}&(old_ids|prior),"Residual 150 disjoint")
    return remaining,plans,fp,comp_index,stats,prior,old_ids,sel,pins

def residual_selection(a,remaining,plans,fp,prior,old_ids,old_selection):
    # Original Step43A helper ranks target pairs using its module SEED.
    # Change only the dynamically loaded private helper namespace for fresh
    # pair selection. Never modify the original script or invoke its lock.
    ns=a.rank.__globals__;orig=ns["SEED"]
    try:
        ns["SEED"]=SEED
        eligible,excluded,overlap,cross=a.candidates_from(remaining,plans,fp,prior|old_ids)
    finally:ns["SEED"]=orig
    need(len(eligible)==N and not excluded and overlap==cross==0,"Remaining encoded eligibility")
    selected=pick_remaining(eligible)
    new_ids={x["plan"]["component_id"] for x in selected.values()}
    need(new_ids=={r["component_id"] for r in remaining} and not new_ids&(prior|old_ids),"Exact residual coverage")
    a_old=[t for x in old_selection.values() for t in x["targets"].values()]
    a_new=[t for x in selected.values() for t in x["targets"].values()]
    for k in ("path","raw_sha256","rgb_sha256","M_sha256","L_sha256","author_id"):
        need(not {t[k] for t in a_old}&{t[k] for t in a_new},"Prior selected target overlap "+k)
    # Compare ALL historical encoded payloads, including cross-level hashes,
    # between new components and the 220 explicitly excluded components.
    def hashes(ids):
        return {v[k] for p in plans if p["component_id"] in ids for v in p["image_payloads"] for k in ("L_sha256","M_sha256")}
    need(not hashes(new_ids)&hashes(prior|old_ids),"Whole-plan encoded overlap")
    return selected

def seal(root,docs):
    dest=root/OUT;need(not dest.is_symlink(),"Unsafe output directory")
    files={k:pack(v) for k,v in docs.items()};files["manifest.json"]=pack({k:sha(v) for k,v in files.items()})
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as d:
            p=Path(d)/"staged";p.mkdir()
            for k,v in files.items():(p/k).write_bytes(v)
            p.rename(dest)
    need(dest.is_dir() and not dest.is_symlink() and {p.name for p in dest.iterdir()}==set(files) and
         all((dest/k).is_file() and not (dest/k).is_symlink() and (dest/k).read_bytes()==v for k,v in files.items()),
         "Existing design differs; do not overwrite")
    return sha(files["manifest.json"])

def lock(root):
    need(os.environ.get("HF_HUB_OFFLINE")=="1","Set HF_HUB_OFFLINE=1")
    directory=root/"experiments/step33"
    for k,v in SCRIPTS.items():checked(directory/k,v)
    a=load(directory,"prepare_step43a_prospective_design.py")
    b=load(directory,"audit_step44b_onepass_evidence.py")
    u=b.utility(root)
    f,rd=u.read_tree(root/BASE/DEV_AUDIT,DEV_PIN);dev=rd("summary.json")
    need(set(f)=={"summary.json"} and dev["status"]=="step44c_old_panel_onepass_cost_frontier_complete_no_inference" and
         dev["script_sha256"]==C_SCRIPT and dev["step44b_exact_result_replay"] is True and
         dev["source_step44b_feature_lock_manifest_sha256"]==DEV_ROUTE_LOCK and
         dev["source_step44b_audit_manifest_sha256"]==DEV_ROUTE_AUDIT and dev["step43_test_artifacts_read"]==0 and
         dev["method_changed"] is False and dev["prospective_evidence"] is False,"Development audit identity")
    # Check design motivation, not a population significance test.
    high=dev["results"]["2M"]
    need(high["matched_policy_diagnostic"]["sampling"]["gate_minus_conditional_expected_bounds"][0]>0 and
         high["costs"]["cold_target_only"]["serialized_body_bytes"]["sustained_strict_saving_min_integer_passes"]==4,
         "Pinned high-cap development decision mismatch")
    remaining,plans,fp,comp_index,stats,prior,old_ids,old_sel,src=old_partition(a,u,root)
    selected=residual_selection(a,remaining,plans,fp,prior,old_ids,old_sel)
    proto=protocol(a,b)
    targets=[(x["plan"],v) for x in selected.values() for v in x["targets"].values()]
    fits=sum(p["history_bytes"]+v["M_bytes"]<=p["budget_caps"][2] for p,v in targets)
    # Original note cap 512 + fixed header + actual escaped JSON alias.
    # Worst-case JSON string expansion <=6xUTF8 length (ASCII control chars).
    max_s_fit=sum(p["history_bytes"]+len(a.HEADER.encode())+len(pack({v["alias"]:""}))+6*512<=p["budget_caps"][2]
                  for p,v in targets)
    source_manifests={**src,**a.PINS,OLD_DESIGN:OLD_PIN,DEV_AUDIT:DEV_PIN,
        "yanami_step44b_onepass_evidence_lock_v1":DEV_ROUTE_LOCK,"yanami_step44b_onepass_evidence_audit_v1":DEV_ROUTE_AUDIT}
    scripts={**a.SCRIPTS,**{"experiments/step33/"+k:v for k,v in SCRIPTS.items()}}
    s=dict(status="step45a_onepass_high_cap_prospective_design_locked_no_inference",script_sha256=own(),
        prior_preflight_components_excluded=len(prior),prior_step43a_components_excluded=len(old_ids),
        step43a_metadata_selection_exact_replay=True,step43_outcomes_not_opened=True,
        residual_components=N,selected_components=N,remaining_unselected_candidates=0,selected_target_images=2*N,
        selected_historical_images=sum(x["plan"]["q"] for x in selected.values()),
        historical_scenario_counts=dict(sorted(Counter(x["plan"]["scenario"] for x in selected.values()).items())),
        exact_cap2_M_fit_targets=fits,exact_cap2_M_infeasible_targets=2*N-fits,
        conservatively_all_possible_valid_note_blocks_fit_cap2_targets=max_s_fit,
        exact_note_feasibility_deferred_until_write=True,
        author_packets=2*N//BATCH,author_items_per_packet=BATCH,verification_items=2*N,
        max_future_sketch_write_attempts=2*N,max_future_generation_attempts=4*N,
        max_future_judge_attempts=0,max_future_local_model_attempts=6*N,
        external_author_and_verifier_calls_excluded_from_local_cap=True,
        minimum_complete_verified_pairs=MIN_PAIRS,minimum_accepted_conditional_draws=MIN_ACCEPTED,
        primary=proto["primary"],selection_sha256=sha(pack(selected)),source_manifests=source_manifests,
        source_scripts=scripts,method_frozen_for_new_test=True,new_split_locked=True,**stats,**FLAGS)
    prior_exclusions=dict(preflight_component_ids=sorted(prior),step43a_component_ids=sorted(old_ids))
    strata=Counter((x["plan"]["scenario"],x["plan"]["q"]) for x in selected.values())
    docs={"summary.json":s,"protocol.json":dict(proto,source_manifests=source_manifests,source_scripts=scripts,script_sha256=own()),
        "selection_private.json":selected,"strata.json":[dict(scenario=k[0],historical_images=k[1],selected=v) for k,v in sorted(strata.items())],
        "prior_exclusions_private.json":prior_exclusions}
    h=seal(root,docs)
    return dict(s,design_manifest_sha256=h)

def selftest():
    # All 150 remaining components; independent target/author IDs and batches.
    # Exercise original metadata selector's encoded collision defense and fresh
    # helper seed isolation through the actual pinned implementation.
    directory=Path(__file__).parent
    a=load(directory,"prepare_step43a_prospective_design.py");b=load(directory,"audit_step44b_onepass_evidence.py")
    def synthetic(i):
        cid=sha(pack(["c",i]));q=3+i%4;sc="scenario"+str(i%4)
        paths=[f"{sc}/images/{i}/{j}.jpg" for j in range(q)]
        payload=[dict(L_sha256=sha(pack(["L",p])),M_sha256=sha(pack(["M",p])),L_bytes=100+j,M_bytes=4000+j) for j,p in enumerate(paths)]
        fp={p:dict(raw_sha256=sha(pack(["raw",p])),rgb_sha256=sha(pack(["rgb",p]))) for p in paths}
        plan=dict(component_id=cid,scenario=sc,sample_id=str(i),q=q,offline_cost_eligible=True,
                  history_bytes=1000,budget_caps=[1500,4000,12000],C_M=1000+sum(v["M_bytes"] for v in payload),
                  history_image_paths=paths,alias_map=[dict(path=p,alias="I"+str(j+1)) for j,p in enumerate(paths)],
                  image_payloads=payload)
        return plan,fp
    pairs=[synthetic(i) for i in range(370)]
    plans=[p for p,_ in pairs];fp={k:v for _,f in pairs for k,v in f.items()}
    prior={p["component_id"] for p in plans[:120]}
    old_candidates,excluded,_,_=a.candidates_from(plans[120:],plans,fp,prior)
    need(not excluded and len(old_candidates)==250,"Synthetic initial scope")
    old_sel,_=a.choose(old_candidates);old_ids={x["plan"]["component_id"] for x in old_sel.values()}
    remaining=[p for p in plans[120:] if p["component_id"] not in old_ids]
    new=residual_selection(a,remaining,plans,fp,prior,old_ids,old_sel)
    need(new==residual_selection(a,list(reversed(remaining)),plans,fp,prior,old_ids,old_sel),"Deterministic ordering")
    need(len(prior|old_ids|{x["plan"]["component_id"] for x in new.values()})==370,"All representatives partition")
    before=a.SEED;need(a.rank.__globals__["SEED"]==before,"Parent seed restored")
    q=protocol(a,b)
    need(q["route"]["feature_script_sha256"]==B_SCRIPT and q["primary"]["cap_index"]==2 and
         q["evaluation"]["generation_upper"]==600 and q["writer"]["writes_upper"]==300,"Protocol limits")
    # Encoded collision added after previous synthetic partition must hard fail.
    remaining[0]["image_payloads"][0]["L_sha256"]=plans[0]["image_payloads"][0]["M_sha256"]
    try:residual_selection(a,remaining,plans,fp,prior,old_ids,old_sel)
    except ValueError:pass
    else:raise ValueError("Cross-parent collision accepted")
    with TemporaryDirectory() as d:
        root=Path(d);doc={"summary.json":{"model_calls":0}}
        pin=seal(root,doc);need(pin==seal(root,doc),"Idempotent seal")
        try:seal(root,{"summary.json":{"model_calls":1}})
        except ValueError:pass
        else:raise ValueError("Overwrite accepted")
    return dict(status="step45a_self_test_passed",synthetic_representatives=370,
        synthetic_preflight_excluded=120,synthetic_step43a_excluded=100,synthetic_residual_selected=150,
        synthetic_targets=300,deterministic_remainder_order=True,distinct_target_and_author_ids=True,
        role_balanced_keys=True,cross_parent_encoded_collision_rejected=True,parent_seed_unchanged=True,
        overwrite_guard=True,primary_protocol_frozen_in_template=True,**FLAGS)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("self-test","lock"))
    p.add_argument("--root",type=Path,default=Path.cwd());args=p.parse_args()
    out=selftest() if args.action=="self-test" else lock(args.root.resolve())
    print(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),flush=True)
if __name__=="__main__":main()
