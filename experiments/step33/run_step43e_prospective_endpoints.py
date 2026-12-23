#!/usr/bin/env python3
"""Step43E: frozen prospective D/S/L/M endpoint evaluation; no policy fitting.
Lock all requests and exact private answer keys before explicitly authorized
local inference. Replay receipts without retries. Step43F replays the sealed
endpoint scores under the unchanged Step43A policy and statistical protocol.
"""
import argparse
import base64
import copy
import fcntl
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE = Path("results/step33")
LOCK = BASE / "yanami_step43e_prospective_endpoints_lock_v1"
RUN = BASE / "yanami_step43e_prospective_endpoints_run_v1"
DECISION_PIN = "b96c3639a26c32a5f4af5ba706de94611ea84827cb8914190616bc34dc215225"
REVIEW_PIN = "c1df54ca303372de7065dc26a646265b8ae66c1d9f782a9bf694af9f65c45a30"
DESIGN_PIN = "c39700c6119ded7f550addeed9aa7ded5d340de5d1c05ce890bdf6cff91884ef"
WRITE_LOCK_PIN = "7f4f4221f187e829504b75f95aa12cb2156c6d1818c0637013eda217f9db0444"
WRITE_RUN_PIN = "0b38a57afe0be28991a88a6521d6c1497f948165672163b71b1e6370e1179ef6"
PINS = {
    "run_step43b_prospective_sketch_write.py": "9287cf16bbcb6eb436b19aa04e182b61d248e484b03a9e84d593d4cf8f93fbcd",
    "review_step43d_prospective_visual.py": "0f03edbec85d67c123aa5f163764b6ed9cf6ed7b1c3c340983d16300a2de1ed8",
    "prepare_step33_yanami_context.py": "6fbe18b9204d6de6d6d72e5cfae2734427111708549b69d7999a4f5bd3721c55",
    "audit_step39b_history_routing.py": "9231e5221d599706edd73e57683dd223b7a0b71a667af729d20323bc4702bd6c",
    "run_step42a_visual_reference.py": "15687e479d3adbf3b23ab7e9b00c8bff6c057373babfdb8011c8f68d0ec31758",
}
VERIFIER_PINS = dict(
    V01="3ac6a756de4aff70a941920de6cd422158dedc71f8f8a6837d4670569a92e09b",
    V02="ec4debb049a525b6e3c89fe3c5d79c3aa4b9e5e3b13a92c2cc72f73f7bfbf01e",
    V03="84cc16d098e2c9a82d516cced09e8f8bdd5ea28f682d944774da6d5a69aab946",
    V04="21415aebd00a7a73ef2f11e6721a064f9590fbf0177cc1dcd3c044e8d686736b",
    V05="e15abcbdb43b87a8880f416fef515befb52cf499b647f6f2f61e3233a97a3d2b",
    V06="7f501a25146f3900ab26e3ff305c2702096e1f532d9bfaf6aa1b973ecd886c70",
    V07="e22aefacc634853785957b6fd88922181c10b48bc29203332c95af2e16a90f8d",
    V08="6c9c1738b3ba8d347b7e6527effd6b0b24c87e837dd8e29774ab61e2221db4d9")
ROLES = ("A", "B")
ARMS = ("D", "S", "L", "M")
N = 100
CAP = 799
FLAGS = dict(source_qa_values_read=0, test_qa_read=0, network_downloads=0,
             new_sketch_writes=0, judge_calls=0, official_qa_generation_calls=0,
             original_results_changed=False, method_frozen_for_new_test=True,
             primary_evaluated=False, primary_positive_evidence=False,
             calibration_authorized=False, independent_human_gold=False,
             risk_guarantee_claimed=False, context_truncation_certified=False,
             complete_prior_exposure_certified=False, prospective_evidence=False)

def need(c, msg):
    if not c:
        raise ValueError(msg)

def enc(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()

def sha(data):
    return hashlib.sha256(data).hexdigest()

def own():
    return sha(Path(__file__).read_bytes())

def module(root, name):
    p = root / "experiments/step33" / name
    need(p.is_file() and not p.is_symlink(), "Missing pinned source: " + str(p))
    raw = p.read_bytes()
    need(sha(raw) == PINS[name], "Pinned source SHA mismatch: " + str(p))
    d = {"__name__": "pinned_step43e_" + p.stem, "__file__": str(p)}
    exec(compile(raw, str(p), "exec"), d)
    return SimpleNamespace(**d)

def dependencies(root, full=True):
    b = module(root, "run_step43b_prospective_sketch_write.py")
    m = b.dependencies(root)
    ctx = module(root, "prepare_step33_yanami_context.py")
    h = module(root, "audit_step39b_history_routing.py")
    bridge = module(root, "run_step42a_visual_reference.py")
    need(b.DESIGN_PIN == DESIGN_PIN and m.g.TASK == bridge.TASK and
         m.g.PROTOCOL["endpoints"].keys() == set(ARMS) and
         m.g.PROTOCOL["primary"]["candidate"] == "BASE_then_L",
         "Frozen endpoint contract")
    m.b, m.ctx, m.h = b, ctx, h
    if full:
        m.v = module(root, "review_step43d_prospective_visual.py")
        m.author, m.rules = m.v.deps(root)
        need(m.author.WRITE_LOCK_PIN == WRITE_LOCK_PIN and
             m.author.WRITE_RUN_PIN == WRITE_RUN_PIN and
             m.author.DESIGN_PIN == DESIGN_PIN, "Parent pin contract")
    return m

def replay_decision(root, m, pin):
    v, a = m.v, m.author
    need(pin == DECISION_PIN, "Use exact completed Step43D decision manifest")
    rows = v.load_sources(root, a, v.SUBMISSION_PIN)
    files, refs, _ = v.assemble(a, rows, m.rules)
    need(a.read_stage(root / v.OUT, REVIEW_PIN) == files,
         "Exact Step43D verifier packet replay mismatch")
    d = a.read_stage(root / v.DECISION, pin)
    need(set(d) == {v.vjson(k) for k in v.VS} | {"pairs_private.json", "summary.json"},
         "Decision member coverage")
    verdicts = {k: d[v.vjson(k)] for k in v.VS}
    need({k: sha(raw) for k, raw in verdicts.items()} == VERIFIER_PINS,
         "Actual verifier submission hashes")
    pairs, report = v.decide(a, rows, refs, verdicts)
    report.update(author_manifest_sha256=v.AUTHOR_PIN,
                  author_submission_manifest_sha256=v.SUBMISSION_PIN,
                  review_manifest_sha256=REVIEW_PIN,
                  design_manifest_sha256=DESIGN_PIN,
                  write_run_manifest_sha256=WRITE_RUN_PIN,
                  script_sha256=PINS["review_step43d_prospective_visual.py"])
    need(a.strict_json(d["pairs_private.json"]) == pairs and
         a.strict_json(d["summary.json"]) == report, "Exact review decision replay mismatch")
    need(report["item_counts"] == {"pass": 200} and
         report["complete_verified_pairs"] == N and
         report["excluded_pairs"] == 0 and report["primary_sample_count_gate_met"] and
         not report["inference_authorized"] and
         all(z["provenance"] == "model_assisted" for z in report["verifiers"].values()),
         "Actual frozen verification gate")
    return rows, pairs, report

def load_panel(root, m, pin):
    need(os.environ.get("HF_HUB_OFFLINE") == "1", "Set HF_HUB_OFFLINE=1")
    rows, pairs, decision = replay_decision(root, m, pin)
    ws, records, notes, w = m.b.replay_write(root, m, DESIGN_PIN,
                                             WRITE_LOCK_PIN, WRITE_RUN_PIN)
    need(ws["write_attempts"] == 200 and ws["stored_sketches"] == 199 and
         ws["write_status_counts"] == {"stored": 199, "over_byte_cap": 1},
         "Frozen writer result")
    _, r = m.b.tree_reader(root / m.b.DESIGN, DESIGN_PIN)
    sel = r("selection_private.json")
    need(sha(enc(sel)) == m.b.SELECT_PIN and set(sel) == set(notes) == set(pairs),
         "Exact locked component coverage")
    expected = {x["plan"]["source_history_sha256"] for x in sel.values()}
    need(len(expected) == N, "Distinct historical dialogue hashes")
    hist = m.h.extract(m.h.source(root, "history_inventory", "histories_private.json", True),
                       expected, 400)
    writer = {(j["episode"], j["role"]): j for j in w.jobs}
    fetch = m.b.image_fetcher(root, m)
    eps = {}
    for ep, x in sorted(sel.items()):
        p = x["plan"]
        raw = hist[p["source_history_sha256"]]
        history, aliases = m.ctx.materialize(raw)
        need(sha(enc(history)) == p["history_sha256"] and
             len(enc(history)) == p["history_bytes"] and
             list(aliases) == p["history_image_paths"] and
             [{"path": k, "alias": v} for k, v in aliases.items()] == p["alias_map"] and
             len(aliases) == p["q"] and
             raw["scenario"] == p["scenario"] and raw["sample_id"] == p["sample_id"],
             "Canonical history/alias binding")
        pair = pairs[ep]
        need(pair["eligible"] and not pair["exclusions"] and
             pair["scenario"] == p["scenario"] and set(pair["items"]) == set(ROLES),
             "Complete pair gate")
        items = {}
        for role in ROLES:
            t, y = x["targets"][role], pair["items"][role]
            author = rows[ep, role]
            j = writer[ep, role]
            need(y["review"]["outcome"] == "pass" and y["author_status"] == "ok" and
                 y["author_id"] == t["author_id"] == author["author_id"] and
                 y["correct_position"] == t["correct_position"] and
                 all(y[k] == t[k] for k in ("alias", "M_sha256", "M_bytes")) and
                 all(j[k] == t[k] for k in ("alias", "path", "L_sha256", "M_sha256",
                                            "L_bytes", "M_bytes", "raw_sha256", "rgb_sha256")) and
                 aliases[t["path"]] == t["alias"], "Exact author/key/target identity")
            lv = fetch(t)
            need(set(lv) == {"L", "M"} and
                 all(sha(lv[a]) == t[a+"_sha256"] and len(lv[a]) == t[a+"_bytes"]
                     for a in ("L", "M")) and
                 lv["M"] == author["image"] == m.b.verify_body(m, w.bodies[j["group"]], j),
                 "Exact writer/author/evaluation pixel binding")
            z = records[j["group"]]
            note = notes[ep].get(t["alias"])
            need((z["status"] == "stored" and z["text"] == note and note is not None) or
                 (z["status"] != "stored" and note is None), "Writer note omission")
            # Only these display fields go to the renderer. Key stays separate.
            display = {k: y[k] for k in ("alias", "question", "options")}
            items[role] = dict(display=display, expected=y["correct_position"],
                               author_id=y["author_id"], path=t["path"],
                               pixels=lv, note=note, note_status=z["status"])
        eps[ep] = dict(plan=p, history=history, aliases=aliases, items=items)
    return eps, decision

def make(m, history, aliases, display, note, path, pixels, arm):
    """Key-free renderer. Nothing from author rationale or verifier decision."""
    need(arm in ARMS and set(display) == {"alias", "question", "options"},
         "Renderer display-only input")
    alias, q, options = display["alias"], display["question"], display["options"]
    need(aliases[path] == alias and isinstance(q, str) and q.strip().endswith("?") and
         set(options) == set(ROLES) and all(isinstance(s, str) and s.strip() for s in options.values()),
         "Question display contract")
    question = (m.g.TASK + "\nHistorical image alias: " + alias + "\n" + q +
                "\nA. " + options["A"] + "\nB. " + options["B"])
    levels = {path: {arm: pixels[arm]}} if arm in ("L", "M") else {}
    allocation = "".join(arm if a == alias and arm in ("L", "M") else "D"
                         for a in aliases.values())
    block = ""
    if arm == "S" and note is not None:
        need(isinstance(note, str) and 0 < len(note.encode()) <= m.w.LIMIT,
             "Stored note bound")
        block = m.w.block({alias: note})
        need(block == m.w.HEADER + enc({alias: note}).decode(), "Exact note bytes")
    prompt, images = m.ctx.render(history, aliases, levels, allocation, question)
    need(images == ([pixels[arm]] if arm in ("L", "M") else []), "Exact attachment scope")
    suffix = "\n\nEvaluation question: " + question + "\nAnswer:"
    need(prompt.endswith(suffix), "Pinned question suffix")
    prompt = prompt[:-len(suffix)] + block + suffix
    body = dict(model=m.b.TAG, messages=[dict(role="user", content=prompt,
                images=[base64.b64encode(im).decode("ascii") for im in images])],
                stream=False, think=False, truncate=False, shift=False,
                options=dict(m.b.OPTIONS), keep_alive="5m")
    hb, nb, ib = len(enc(history)), len(block.encode()), sum(map(len, images))
    return body, dict(history_bytes=hb, note_block_bytes=nb, image_bytes=ib,
                      memory_bytes=hb+nb+ib, prompt_bytes=len(prompt.encode()),
                      serialized_body_bytes=len(enc(body)), attachment_hashes=[sha(im) for im in images],
                      question_sha256=sha(question.encode()))

def schedule(m, eps):
    jobs, bodies, links = [], {}, {}
    for ep, x in sorted(eps.items()):
        plan = x["plan"]
        caps = plan["budget_caps"]
        need(len(caps) == 3 and caps[0] < caps[1] < caps[2] and
             len(enc(x["history"])) == plan["history_bytes"] <= caps[0],
             "Frozen cap/history accounting")
        for role in ROLES:
            y = x["items"][role]
            need(y["expected"] in ROLES, "Private answer key")
            local = {}
            for arm in ARMS:
                body, costs = make(m, x["history"], x["aliases"], y["display"],
                                   y["note"], y["path"], y["pixels"], arm)
                gid = sha(enc(body))
                logical_id = sha(enc(["step43e-v1", ep, role, arm]))
                j = dict(logical_id=logical_id, episode=ep, question_role=role, arm=arm,
                         component_id=plan["component_id"], scenario=plan["scenario"],
                         historical_image_count=plan["q"], alias=y["display"]["alias"],
                         author_id=y["author_id"], expected=y["expected"],
                         note_status=y["note_status"], effective_arm="D" if arm=="S" and y["note"] is None else arm,
                         budget_caps=caps, budget_fits_zero_based_indices=[
                             i for i, cap in enumerate(caps) if costs["memory_bytes"] <= cap],
                         request_sha256=gid, target_L_sha256=sha(y["pixels"]["L"]),
                         target_M_sha256=sha(y["pixels"]["M"]), **costs)
                if gid in bodies:
                    need(bodies[gid] == body, "Request hash collision")
                else:
                    bodies[gid] = body
                links.setdefault(gid, []).append(j)
                jobs.append(j)
                local[arm] = (body, j)
            need(len({j["question_sha256"] for _, j in local.values()}) == 1,
                 "Question changed across arms")
            d, s, l, high = (local[a][0] for a in ARMS)
            need((d == s) == (y["note"] is None), "Exact missing S/D alias")
            a, b = copy.deepcopy(l), copy.deepcopy(high)
            a["messages"][0]["images"] = b["messages"][0]["images"] = []
            need(a == b and l != high, "Only L/M image payload may change")
    physical = []
    for k, group in links.items():
        j = group[0]
        need(len(group)==1 or (len(group)==2 and {g["arm"] for g in group}=={"D", "S"} and
             len({(g["episode"],g["question_role"],g["expected"]) for g in group})==1 and
             all(g["effective_arm"]=="D" for g in group)), "Unexpected request alias")
        physical.append(dict(request_sha256=k, logical_ids=[g["logical_id"] for g in group],
                             serialized_body_bytes=j["serialized_body_bytes"],
                             prompt_bytes=j["prompt_bytes"], image_bytes=j["image_bytes"],
                             attachment_hashes=j["attachment_hashes"]))
    physical.sort(key=lambda j: (sha(enc(["step43e-order-v1", j["request_sha256"]])), j["request_sha256"]))
    need(len(jobs)==len(eps)*8 and len({j["logical_id"] for j in jobs})==len(jobs),
         "Logical question/arm coverage")
    return SimpleNamespace(jobs=jobs, physical=physical, bodies=bodies)

def costs(x):
    out={}
    for arm in ARMS:
        js=[j for j in x.jobs if j["arm"]==arm]
        sums={f+"_total":sum(j[f] for j in js) for f in (
              "history_bytes","note_block_bytes","image_bytes","memory_bytes",
              "prompt_bytes","serialized_body_bytes")}
        out[arm]=dict(questions=len(js), **sums,
             budget_fit_counts=[sum(i in j["budget_fits_zero_based_indices"] for j in js) for i in range(3)],
             effective_arm_counts=dict(Counter(j["effective_arm"] for j in js)))
    return out

def prepare(root, m, pin):
    eps, decision = load_panel(root,m,pin)
    x=schedule(m,eps)
    c=costs(x)
    need(len(eps)==100 and len(x.jobs)==800 and len(x.physical)==CAP and
         c["D"]["budget_fit_counts"]==c["S"]["budget_fit_counts"]==[200]*3 and
         c["S"]["effective_arm_counts"]=={"S":199,"D":1} and
         c["L"]["budget_fit_counts"]==[191,200,200] and c["M"]["budget_fit_counts"]==[1,35,197],
         "Actual frozen endpoint schedule/cost replay")
    info=dict(status="step43e_prospective_endpoints_locked_authorization_pending",
              components=len(eps),questions=2*len(eps),logical_slots=len(x.jobs),
              unique_requests=len(x.physical),exact_D_S_aliases=len(x.jobs)-len(x.physical),
              generation_authorization_required=len(x.physical),judge_authorization_required=0,
              by_scenario=decision["by_scenario"],costs=c,model_calls=0,
              new_pool_histories_decoded=len(eps),new_authored_questions_bound=2*len(eps),
              inference_authorized=False,evaluation_authorized=False,**FLAGS)
    protocol=dict(version="step43e_prospective_endpoints_v1",script_sha256=own(),
                  source_scripts=PINS,design_manifest_sha256=DESIGN_PIN,
                  write_lock_manifest_sha256=WRITE_LOCK_PIN,write_run_manifest_sha256=WRITE_RUN_PIN,
                  review_manifest_sha256=REVIEW_PIN,decision_manifest_sha256=pin,
                  locked_design=m.g.PROTOCOL,physical_attempt_cap=len(x.physical),
                  logical_jobs_sha256=sha(enc(x.jobs)),physical_schedule_sha256=sha(enc(x.physical)),
                  execution="Endpoint-only; no adaptive choice, no judge, no retry, no primary analysis. "
                            "Private key absent from render and API request; exact request aliases share one receipt.",
                  **FLAGS)
    x.files={"protocol.json":protocol,"jobs_private.json":x.jobs,
             "physical_schedule_private.json":x.physical,"summary.json":info}
    x.info=info
    return x

def intent(m,k):
    return dict(cell=k,model=m.b.TAG,digest=m.b.DIGEST,request_sha256=k)

def verify_body(m, j, b):
    need(sha(enc(b))==j["request_sha256"] and len(enc(b))==j["serialized_body_bytes"] and
         set(b)=={"model","messages","stream","think","truncate","shift","options","keep_alive"} and
         b["model"]==m.b.TAG and b["options"]==m.b.OPTIONS and b["keep_alive"]=="5m" and
         all(b[k] is False for k in ("stream","think","truncate","shift")) and
         len(b["messages"])==1, "Physical request replay")
    msg=b["messages"][0]
    need(set(msg)=={"role","content","images"} and msg["role"]=="user" and
         len(msg["content"].encode())==j["prompt_bytes"], "Message shape")
    imgs=[base64.b64decode(v,validate=True) for v in msg["images"]]
    need(len(imgs)<=1 and all(im[:2]==b"\xff\xd8" for im in imgs) and
         [sha(im) for im in imgs]==j["attachment_hashes"] and
         sum(map(len,imgs))==j["image_bytes"],"Physical attachment replay")

def validate_result(m,z):
    need(type(z["scoreable"]) is bool, "Receipt scoreability")
    if z["scoreable"]:
        t,a=z["telemetry"],z["candidate_answer"]
        need(z["status"]=="generated" and z["operational_compatible"] is True and
             t["operational_compatible"] is True and t["done_reason"]=="stop" and
             all(t["checks"].values()) and t["reported_model"]["digest"]==m.b.DIGEST and
             t["reported_model"]["context_length"]==32768 and t["reported_model"]["identity_matches"] is True and
             isinstance(a,str) and t["output_sha256"]==sha(a.encode()) and
             t["output_bytes"]==len(a.encode()) and m.b.valid_hash(z["response_sha256"]) and
             type(z["wall_seconds"]) in (int,float) and math.isfinite(z["wall_seconds"]) and z["wall_seconds"]>=0,
             "Scoreable receipt telemetry")
    else:
        need(z["status"] in ("failed","interrupted","context_flagged") and
             z["operational_compatible"] is False, "Unscoreable receipt")

def execute(m,x,out,api,verify,resume,verbose=True):
    need(out.is_dir() and not out.is_symlink(), "Unsafe run directory")
    g=out/"generation";need(not g.is_symlink(), "Unsafe generation journal")
    for sub in ("intents","receipts"):
        p=g/sub;need(not p.is_symlink(), "Unsafe journal")
        p.mkdir(parents=True,exist_ok=True)
        need(all(q.is_file() and not q.is_symlink() for q in p.iterdir()),"Unsafe journal member")
    names=lambda s:{p.name for p in (g/s).iterdir()}
    order=[j["request_sha256"]+".json" for j in x.physical]
    existing=names("intents")
    need(names("receipts")<=existing and existing==set(order[:len(existing)]) and
         len(set(order))==len(order), "Strict physical attempt prefix")
    rs={}
    for i,j in enumerate(x.physical,1):
        k=j["request_sha256"];body=x.bodies[k];verify_body(m,j,body)
        if k+".json" not in existing:
            verify()
        z=m.a.call_once(out,"generation",k,body,dict(tag=m.b.TAG,digest=m.b.DIGEST),api,
             lambda raw,ps,ident:m.a.parse_generation(raw,ps,ident,{"diag":m.diag}),
             resume,len(x.physical))
        validate_result(m,z);rs[k]=z
        if verbose and (i%10==0 or i==len(x.physical)):
            print(json.dumps(dict(completed=i,total=len(x.physical),phase="generation",
                                  scoreable=sum(v["scoreable"] for v in rs.values()))),flush=True)
    need(names("intents")==names("receipts")==set(order),"Complete physical journal coverage")
    return rs

def score(j,z):
    if not z["scoreable"]:
        return dict(status=z["status"],answer=None,interval=[0,1],explicit_unknown=False)
    a=z["candidate_answer"].strip()
    if a=="UNKNOWN":
        return dict(status="abstain",answer=a,interval=[0,0],explicit_unknown=True)
    if a not in ROLES:
        return dict(status="malformed",answer=None,interval=[0,1],explicit_unknown=False)
    v=int(a==j["expected"])
    return dict(status="correct" if v else "wrong",answer=a,interval=[v,v],explicit_unknown=False)

def report(x,rs,pin,lock_pin):
    need(set(rs)=={p["request_sha256"] for p in x.physical}, "Receipt result coverage")
    scores={j["logical_id"]:dict(j,**score(j,rs[j["request_sha256"]])) for j in x.jobs}
    endpoints={}
    for arm in ARMS:
        a=[j for j in scores.values() if j["arm"]==arm]
        lower,upper=(sum(j["interval"][i] for j in a) for i in (0,1))
        endpoints[arm]=dict(questions=len(a),correct_bounds=[lower,upper],
             accuracy_bounds=[lower/len(a),upper/len(a)],status_counts=dict(Counter(j["status"] for j in a)),
             exact_UNKNOWN=sum(j["explicit_unknown"] for j in a))
    # Physical alias must share the same interval and abstention status.
    for p in x.physical:
        a=[scores[k] for k in p["logical_ids"]]
        need(all((v["interval"],v["answer"],v["status"])==(a[0]["interval"],a[0]["answer"],a[0]["status"])
                 for v in a),"Exact alias score replay")
    summary=dict(status="step43e_prospective_endpoints_complete_policy_analysis_pending",
             decision_manifest_sha256=pin,lock_manifest_sha256=lock_pin,
             design_manifest_sha256=DESIGN_PIN,write_run_manifest_sha256=WRITE_RUN_PIN,
             script_sha256=own(),components=len({j["episode"] for j in x.jobs}),
             questions=len(x.jobs)//4,logical_slots=len(x.jobs),physical_requests=len(rs),
             generation_attempt_slots=len(rs),model_calls=len(rs),
             interrupted_without_receipt=sum(z["status"]=="interrupted" for z in rs.values()),
             physical_generation_status_counts=dict(Counter(z["status"] for z in rs.values())),
             logical_scoring_status_counts=dict(Counter(z["status"] for z in scores.values())),
             endpoints=endpoints,costs=costs(x),new_pool_histories_decoded=len(x.jobs)//8,
             new_authored_questions_bound=len(x.jobs)//4,inference_authorized=True,
             evaluation_authorized=True,evaluation_executed=True,prospective_endpoint_outcomes_collected=True,
             scope="Unrestricted endpoints, not budget-feasible policies. No primary result yet; "
                   "Step43F must use frozen Step43A routes, shared unknowns and component bootstrap. "
                   "Model calls count consumed attempt slots, not confirmed API delivery.",**FLAGS)
    return summary,scores

def authorization(pin,lock_pin,cap):
    return dict(decision_manifest_sha256=pin,lock_manifest_sha256=lock_pin,
                script_sha256=own(),authorized_generation_calls=cap,authorized_judge_calls=0)

def check_lock(root,m,pin,lock_pin):
    data,r=m.b.tree_reader(root/LOCK,lock_pin)
    x=prepare(root,m,pin)
    need(set(data)==set(x.files) and all(r(n)==v for n,v in x.files.items()),
         "Exact endpoint lock replay mismatch")
    return x

def expected_members(x):
    return {"authorization.json","summary.json","scores_private.json"} | {
        f"generation/{sub}/{j['request_sha256']}.json"
        for sub in ("intents","receipts") for j in x.physical}

def run(root,m,pin,lock_pin,cap,resume):
    need(pin==DECISION_PIN and m.b.valid_hash(lock_pin) and cap==CAP,
         "Exact lock and explicit authorization of 799 generation attempt slots required")
    x=check_lock(root,m,pin,lock_pin)
    api,verify=m.b.api_for(m)
    out=root/RUN;auth=authorization(pin,lock_pin,cap)
    guard=root/BASE/".step43e_endpoint_guard"
    need(not guard.is_symlink(),"Unsafe run guard")
    with guard.open("a+b") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(not out.is_symlink() and not (out/"manifest.json").exists(),"Preserve sealed endpoint run")
        if resume:
            need(out.is_dir() and not (out/"authorization.json").is_symlink() and
                 m.a.read(out/"authorization.json")==auth,"Resume authorization mismatch")
        else:
            need(not out.exists(),"Unfinished run exists: use resume")
            verify();out.mkdir();m.a.journal(out/"authorization.json",auth)
        try:
            rs=execute(m,x,out,api,verify,resume)
        except m.a.Paused:
            n=len(list((out/"generation/intents").glob("*.json")))
            return dict(status="step43e_paused_attempt_consumed",attempt_slots_consumed=n,
                        remaining_attempt_slots=cap-n,resume_only=True,
                        inference_authorized=True,evaluation_authorized=True,**FLAGS)
        verify()
        summary,scores=report(x,rs,pin,lock_pin)
        m.a.save_equal(out/"scores_private.json",scores)
        m.a.save_equal(out/"summary.json",summary)
        need(not any(p.is_symlink() for p in out.rglob("*")) and
             {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}==expected_members(x),
             "Run member coverage")
        return dict(summary,run_manifest_sha256=m.a.seal(out))

def replay_run(root,m,pin,lock_pin,run_pin):
    x=check_lock(root,m,pin,lock_pin)
    data,r=m.b.tree_reader(root/RUN,run_pin)
    need(set(data)==expected_members(x) and
         r("authorization.json")==authorization(pin,lock_pin,len(x.physical)),
         "Exact sealed run authorization/member coverage")
    rs={}
    for j in x.physical:
        k=j["request_sha256"]
        verify_body(m,j,x.bodies[k])
        ip=r(f"generation/intents/{k}.json");rp=r(f"generation/receipts/{k}.json")
        need(ip==rp["intent"]==intent(m,k),"Sealed request identity")
        z=rp["result"];validate_result(m,z);rs[k]=z
    s,sc=report(x,rs,pin,lock_pin)
    need(s==r("summary.json") and sc==r("scores_private.json"),"Exact score replay mismatch")
    return s,sc,x

def selftest(m):
    import io,struct
    from PIL import Image
    eps={}
    for i in range(2):
        ep=f"MOCK{i}";paths=[ep+"/a.png",ep+"/b.png"]
        raw=dict(history_image_paths=paths,unique_history_images=2,image_occurrences=2,
                 turns=[dict(turn=0,role="user",parts=[dict(type="text",text="Compare these."),
                       *[dict(type="image",path=p,source_image_index=j+5) for j,p in enumerate(paths)]]),
                        dict(turn=0,role="assistant",parts=[dict(type="text",text="Recorded.")])])
        h,al=m.ctx.materialize(raw)
        items={}
        for j,(role,p) in enumerate(zip(ROLES,paths)):
            rgb=bytes((k*13+k//181+i*17+j*41)%256 for k in range(256*256*3))
            buf=io.BytesIO();Image.frombytes("RGB",(256,256),rgb).save(buf,format="PNG");img=buf.getvalue()
            fp=dict(bytes=len(img),raw_sha256=sha(img),
                    rgb_sha256=sha(b"RGBv1\0"+struct.pack(">QQ",256,256)+rgb),width=256,height=256)
            lv=m.renderer.encode(img,fp)
            items[role]=dict(display=dict(alias=al[p],question="Which feature is visible?",
                                         options={"A":"Red","B":"Blue"}),
                             expected=role,author_id=ep+role,path=p,pixels=lv,
                             note=None if i==1 and j==1 else "A visible object.",
                             note_status="over_byte_cap" if i==1 and j==1 else "stored")
        eps[ep]=dict(history=h,aliases=al,items=items,
                     plan=dict(history_bytes=len(enc(h)),budget_caps=[1000,20000,1000000],
                               q=2,component_id=ep,scenario="mock"))
    # Different historical dialogues must have distinct actual rendered bodies.
    eps["MOCK1"]["history"][0]["parts"][0]["text"]="Compare two historical pictures."
    eps["MOCK1"]["plan"]["history_bytes"]=len(enc(eps["MOCK1"]["history"]))
    x=schedule(m,eps)
    need(len(x.jobs)==16 and len(x.physical)==15,"Synthetic alias count")
    alt=copy.deepcopy(eps)
    for q in alt.values():
        for y in q["items"].values():
            y["expected"]="B" if y["expected"]=="A" else "A"
            y["private_verifier_reason"]="MUST NOT ENTER REQUEST"
    y=schedule(m,alt)
    need(x.bodies==y.bodies and x.physical==y.physical and x.jobs!=y.jobs,"Private key isolation")
    seen=[]
    def mock(path,body=None):
        if path=="/api/ps":
            return dict(models=[dict(name=m.b.TAG,digest=m.b.DIGEST,context_length=32768)])
        need(path=="/api/chat" and sha(enc(body)) not in seen,"Mock retry")
        seen.append(sha(enc(body)));i=len(seen)
        if i==3:raise TimeoutError("synthetic")
        answer=[" A ","B","UNKNOWN","I think A"][i%4]
        return dict(model=m.b.TAG,done=True,done_reason="length" if i==5 else "stop",
                    prompt_eval_count=100,eval_count=2,message=dict(content=answer))
    with TemporaryDirectory() as td:
        out=Path(td)
        try:execute(m,x,out,mock,lambda:None,False,False)
        except m.a.Paused:need(len(seen)==3,"Mock consumed failed attempt")
        else:raise AssertionError("Missing mock pause")
        k=x.physical[3]["request_sha256"]
        m.a.journal(out/"generation/intents"/(k+".json"),intent(m,k))
        rs=execute(m,x,out,mock,lambda:None,True,False)
        need(len(seen)==14 and len(rs)==15 and
             rs==execute(m,x,out,mock,lambda:None,True,False),"Strict no retry")
        s,sc=report(x,rs,"mock-decision","mock-lock")
        need(s["interrupted_without_receipt"]==1 and s["logical_scoring_status_counts"].get("malformed",0)>0 and
             s["logical_scoring_status_counts"].get("abstain",0)>0,"Exact score/unknown distinctions")
        a=dict(expected="A")
        need(score(a,dict(scoreable=True,candidate_answer="UNKNOWN"))["interval"]==[0,0] and
             score(a,dict(scoreable=True,candidate_answer="UNKNOWN"))["explicit_unknown"] and
             score(a,dict(scoreable=True,candidate_answer="Unknown"))["interval"]==[0,1] and
             score(a,dict(scoreable=True,candidate_answer=" B "))["interval"]==[0,0],"Strict parser")
    return dict(status="step43e_self_test_passed",synthetic_components=2,synthetic_logical_slots=16,
                synthetic_physical_requests=15,private_answer_key_isolation=True,
                exact_missing_S_D_alias=True,exact_L_M_only_payload_change=True,
                exact_bytes_and_strict_scoring=True,interruption_no_retry=True,
                mock_attempt_slots=15,mocked_chat_posts=14,
                model_calls=0,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","lock","run","resume","verify"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--decision-manifest")
    p.add_argument("--lock-manifest")
    p.add_argument("--run-manifest")
    p.add_argument("--authorize-generation-calls",type=int)
    a=p.parse_args();root=a.root.resolve()
    m=dependencies(root,full=a.action!="self-test")
    if a.action=="self-test":
        z=selftest(m)
    elif a.action=="lock":
        need(a.decision_manifest==DECISION_PIN,"Pass exact Step43D decision manifest")
        need(not (root/RUN).exists(),"Existing endpoint run; preserve lock")
        x=prepare(root,m,a.decision_manifest)
        z=dict(x.info,lock_manifest_sha256=m.b.seal_lock(root/LOCK,x.files))
    elif a.action=="verify":
        need(a.decision_manifest==DECISION_PIN and m.b.valid_hash(a.lock_manifest) and
             m.b.valid_hash(a.run_manifest),"Exact decision/lock/run pins required")
        s,_,_=replay_run(root,m,a.decision_manifest,a.lock_manifest,a.run_manifest)
        z=dict(status="step43e_exact_endpoint_replay_verified",components=s["components"],
               questions=s["questions"],physical_requests=s["physical_requests"],
               run_manifest_sha256=a.run_manifest,model_calls=0,**FLAGS)
    else:
        z=run(root,m,a.decision_manifest,a.lock_manifest,a.authorize_generation_calls,a.action=="resume")
    print(json.dumps(z,indent=2,ensure_ascii=False,allow_nan=False),flush=True)

if __name__=="__main__":
    main()
