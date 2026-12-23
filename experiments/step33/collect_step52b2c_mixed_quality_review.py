#!/usr/bin/env python3
"""Append-only Step52B.2C amendment and descriptive collection.
Original Step52B.2B dual-human protocol not satisfied. R1 self-attested human
answer-only; R2 model-assisted HTML file input, actual per-image visual access
not independently verified. No inference, no source repair or repurposing.
"""
import argparse,collections,hashlib,io,json,math,os,sys,tempfile,unicodedata,zipfile
from pathlib import Path

BASE=Path("results/step33")
OLD=BASE/"bamo_step52b2b_seed_human_quality_lock_v1"
AMEND=BASE/"bamo_step52b2c_mixed_quality_amendment_v1"
OUT=BASE/"bamo_step52b2c_mixed_quality_collect_v1"
PREVIOUS_SCRIPT="6d37a8f656d6ab575dd2c3aca9577a4da4962143f0a7f59906f811f275c03146"
RAW_SHA={"R1":"10eff8d22149547c69a91d562b69855d21c62dd5883ded53b9742404083c6dc8",
         "R2":"27517b8042dc4a3b51b5e7ac8f2cd1da7277b4aac66d356ed995b283cc459a54"}
PACKET={"R1":"2a0a95202ae067665c883864750a815e81d8b6a62044557aa1eb456ac0ea05d3",
        "R2":"3ac871ad4cfdf4dd5bdc2a7b0fe9be303dff1ee2427ba3e97aab4a68c6fd164c"}
MODEL="deepseek-v4-1-flash-261214"
DOMAINS=("chart","map","web");LABELS=("A","B","C","D")
DECISIONS=LABELS+("ambiguous","neither","unverifiable")
N=60;H=4;Q=240
FLAGS=dict(new_model_calls=0,new_judge_calls=0,new_network_requests=0,new_network_downloads=0,
    new_endpoint_model_calls=0,prior_endpoint_values_read=0,original_results_changed=False,
    original_labels_changed=False,source_dataset_modified=False,old_human_protocol_satisfied=False,
    second_independent_human_review_completed=False,independent_human_gold_certified=False,
    reviewer_identity_independently_authenticated=False,model_visual_access_certified=False,
    model_response_provenance_independently_authenticated=False,prior_external_transmission_rights_certified=False,
    source_license_certified=False,complete_prior_exposure_certified=False,historical_independence_certified=False,
    pretraining_exposure_certified=False,raw_qa_or_images_newly_exported=False,individual_review_rows_exported_by_this_script=False,
    samples_assigned_to_calibration=0,samples_assigned_to_test=0,large_sample_collection_authorized=False,
    endpoint_inference_authorized=False,evaluation_authorized=False,calibration_authorized=False,
    prospective_evidence=False,primary_evaluated=False,primary_positive_evidence=False,risk_guarantee_claimed=False)

def need(x,msg):
    if not x:raise ValueError(msg)
def enc(v):return json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def dec(b):return json.loads(b)
def sha(b):return hashlib.sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def read(p):
    need(p.is_file() and not p.is_symlink(),"Missing or linked input: "+p.name)
    return p.read_bytes()
def file_sha(p):
    need(p.is_file() and not p.is_symlink(),"Missing or linked member: "+p.name)
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024**2),b""):h.update(b)
    return h.hexdigest()
def put(p,b):
    with p.open("xb") as f:f.write(b);f.flush();os.fsync(f.fileno())
def seal(d,files):
    d.parent.mkdir(parents=True,exist_ok=True);d.mkdir(mode=0o700)
    for k,v in files.items():put(d/k,v)
    m=enc({k:sha(v) for k,v in files.items()});put(d/"manifest.json",m);return sha(m)
def manifest(d,pin):
    need(d.is_dir() and not d.is_symlink(),"Missing sealed directory: "+d.name)
    b=read(d/"manifest.json");need(sha(b)==pin,"Manifest pin mismatch: "+d.name)
    m=dec(b);need(isinstance(m,dict) and set(m)=={p.name for p in d.iterdir()}-{"manifest.json"},"Manifest coverage mismatch")
    for k,h in m.items():
        need(Path(k).name==k and k not in (".","..") and file_sha(d/k)==h,"Member tamper: "+str(k))
    return m
def member(d,m,k):
    b=read(d/k);need(sha(b)==m[k],"Member changed: "+k);return b
def pr(x):print(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
def norm(x):return " ".join(unicodedata.normalize("NFKC",x).casefold().split())
def original(pin):
    # Native key bytes may be hashed opaquely as a seal member; NEVER decode here.
    m=manifest(OLD,pin)
    s=dec(member(OLD,m,"summary.json"));p=member(OLD,m,"protocol.json")
    need(s["script_sha256"]==PREVIOUS_SCRIPT and sha(p)==s["protocol_sha256"] and
        s["status"]=="step52b2b_human_quality_pilot_locked_two_blind_reviews_pending" and
        s["selected_episodes"]==N and s["selected_questions"]==Q and s["excluded_from_future_calibration_and_test"]==N and
        s["selected_by_domain"]=={d:20 for d in DOMAINS} and s["packet_sha256_by_role"]==PACKET,
        "Original lock identity/state mismatch")
    sel=dec(member(OLD,m,"selection_private.json"));qua=dec(member(OLD,m,"quarantine_private.json"))
    need(len(sel)==len(qua)==N,"Selection/quarantine coverage")
    expected={}
    for e in sel:
        need(e["domain"] in DOMAINS and len(e["question_ids"])==H,"Invalid episode")
        for q in e["question_ids"]:
            need(q not in expected,"Duplicate question ID")
            expected[q]=(e["episode_id"],e["domain"])
    need(len(expected)==Q and len({v[0] for v in expected.values()})==N and
         {e["episode_id"] for e in sel}=={e["episode_id"] for e in qua} and
         collections.Counter(e["domain"] for e in sel)=={d:20 for d in DOMAINS},"Lock/quarantine binding mismatch")
    return m,s,expected
def find_inputs(folder):
    out={}
    for role,want in RAW_SHA.items():
        candidates=[]
        for p in sorted(folder.glob("step52b2b_"+role+"*.json")):
            if p.is_file() and not p.is_symlink() and p.stat().st_size<=4*1024**2:
                b=read(p)
                if sha(b)==want:candidates.append((str(p),b))
        need(bool(candidates),"Exact uploaded "+role+" SHA256 not found; keep original file unchanged")
        out[role]=candidates[0][1]
    return out
def parse_review(raw,role,expected,pins=None,hashes=None,model=None):
    pins=PACKET if pins is None else pins;hashes=RAW_SHA if hashes is None else hashes;model=MODEL if model is None else model
    need(sha(raw)==hashes[role],"Review receipt SHA mismatch: "+role)
    x=dec(raw)
    need(x["role"]==role and x["packet_sha256"]==pins[role],"Wrong packet: "+role)
    who=x["reviewer_pseudonym"]
    need(isinstance(who,str) and 0<len(who.strip())<=80,"Reviewer identity missing")
    if role=="R1":
        need(x["schema"]=="step52b2b-human-review-v1" and x["independent_human_attestation"] is True and
             x["complete"] is False,"Original R1 self-attested answer-only draft identity changed")
    else:
        need(x["schema"]=="step52b2b-model-review-v1" and x["provenance"]=="model_assisted" and
             x["model"]==model and x["independent_human_attestation"] is False and x["complete"] is True,
             "R2 model provenance mismatch")
    r=x["responses"]
    need(isinstance(r,dict) and set(r)==set(expected),"Question-ID coverage mismatch: "+role)
    for v in r.values():
        need(isinstance(v,dict) and set(v)=={"decision","evidence"} and v["decision"] in DECISIONS
             and isinstance(v["evidence"],str) and len(v["evidence"])<=2000,"Invalid choice/evidence")
    n=sum(bool(v["evidence"].strip()) for v in r.values())
    need(n==(0 if role=="R1" else len(expected)),"Observed evidence coverage changed")
    return x,n
def protocol(pin):
    return dict(stage="Step52B.2C",amendment_kind="Post-collection, before native-key comparison; descriptive protocol amendment, NOT preregistered confirmation",
        original_lock_manifest_sha256=pin,original_lock_script_sha256=PREVIOUS_SCRIPT,
        raw_review_sha256=RAW_SHA,original_packet_sha256=PACKET,episodes=N,questions=Q,
        domain_episodes={d:20 for d in DOMAINS},
        original_protocol_disposition="Not completed as written: required 2 independent humans and visual evidence per question. No overwrite, no fake evidence.",
        r1_provenance="Self-attested human, complete choices but draft flag false; 240 absent evidence fields; choices accepted ONLY in this descriptive amendment.",
        r2_provenance="Model-assisted DeepSeek record, 240 model answers and supplied evidence, not independent human; model identity a file declaration.",
        r2_input_user_report="The original self-contained R2 HTML file was directly provided to the model, not separate independently verified image inputs. User reports no R1 answers or native keys supplied. Embedded images do not establish pixel access.",
        r2_scope="Ancillary comparison only; do not treat model explanations or agreement as visual validity, human gold, or adjudication.",
        primary_descriptive="R1 vs native labels, exact counts and abstentions, per-domain and full-episode agreement; R2 and R1/R2 agreement secondary. Include all 240 choices, no replacement, no selective exclusions.",
        interval_rule="Approximate 95% episode-level Wilson intervals per domain and separately for the equal-domain pilot pooled table (descriptive approximation, not finite-population design-based inference). Question-level fractions are descriptive; no iid-question confidence interval.",
        quarantine_rule="All original 60 images remain development-exposed and excluded from future calibration/test. No source relabeling, no selection of future test items and no large-scale collection gate.",
        external_model_attempts="Unknown: 240 recorded model decisions are not 240 verified API calls. No new model calls by this script.",
        **FLAGS)
def amend(pin,folder):
    need(not AMEND.exists(),"Amendment already sealed; no overwrite")
    _,s,ids=original(pin)
    raw=find_inputs(folder)
    a,na=parse_review(raw["R1"],"R1",ids);b,nb=parse_review(raw["R2"],"R2",ids)
    need(norm(a["reviewer_pseudonym"])!=norm(b["reviewer_pseudonym"]),"Reviewer identity collision")
    p=protocol(pin)
    summary=dict(status="step52b2c_mixed_quality_amendment_locked_native_comparison_pending",script_sha256=own(),
        protocol_sha256=sha(enc(p)),original_lock_manifest_sha256=pin,review_input_sha256=RAW_SHA,
        episodes=N,questions=Q,human_choices=Q,model_choices=Q,human_evidence_nonblank=na,model_evidence_nonblank=nb,
        native_key_values_decoded=0,original_double_human_protocol_retained=True,original_all_60_quarantined=True,
        user_reported_model_received_html=True,**FLAGS)
    apin=seal(AMEND,{"summary.json":enc(summary),"protocol.json":enc(p),
        "R1_original_private.json":raw["R1"],"R2_original_private.json":raw["R2"]})
    pr({**summary,"amendment_manifest_sha256":apin})
def wilson(k,n):
    need(n>0 and 0<=k<=n,"Invalid counts")
    z=1.959963984540054;p=k/n;d=1+z*z/n
    a=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0.,a-h),min(1.,a+h)]
def metrics(keys,a,b):
    def scope(domain):
        ids=[q for q,k in keys.items() if domain is None or k["domain"]==domain]
        cnt=collections.Counter({k:0 for k in (
            "R1_matches_native","R2_matches_native","R1_R2_exact_agreement","both_match_native","both_same_alternative_letter",
            "R1_nonletter","R2_nonletter","at_least_one_nonletter","R1_letter_mismatch","R2_letter_mismatch",
            "R1_match_R2_not","R2_match_R1_not","neither_matches_native")})
        episodes=collections.defaultdict(list)
        for q in ids:
            u=a[q]["decision"];v=b[q]["decision"];k=keys[q]["native_key"];x=u==k;y=v==k
            cnt["R1_matches_native"]+=x;cnt["R2_matches_native"]+=y;cnt["R1_R2_exact_agreement"]+=u==v
            cnt["both_match_native"]+=x and y;cnt["both_same_alternative_letter"]+=u==v and u in LABELS and not x
            cnt["R1_nonletter"]+=u not in LABELS;cnt["R2_nonletter"]+=v not in LABELS
            cnt["at_least_one_nonletter"]+=u not in LABELS or v not in LABELS
            cnt["R1_letter_mismatch"]+=u in LABELS and not x;cnt["R2_letter_mismatch"]+=v in LABELS and not y
            cnt["R1_match_R2_not"]+=x and not y;cnt["R2_match_R1_not"]+=y and not x
            cnt["neither_matches_native"]+=not x and not y
            episodes[keys[q]["episode_id"]].append((x,y,u==v))
        need(all(len(v)==H for v in episodes.values()),"Incomplete episode")
        ep=len(episodes)
        ec={"R1_all_four_match_native":sum(all(z[0] for z in v) for v in episodes.values()),
            "R2_all_four_match_native":sum(all(z[1] for z in v) for v in episodes.values()),
            "both_all_four_match_native":sum(all(z[0] and z[1] for z in v) for v in episodes.values()),
            "R1_R2_all_four_agree":sum(all(z[2] for z in v) for v in episodes.values())}
        return dict(questions=len(ids),episodes=ep,question_counts=dict(cnt),
           R1_decisions={k:sum(a[q]["decision"]==k for q in ids) for k in DECISIONS},
           R2_decisions={k:sum(b[q]["decision"]==k for q in ids) for k in DECISIONS},
           episode_counts=ec,episode_fractions={k:v/ep for k,v in ec.items()},
           episode_wilson_95_approx={k:wilson(v,ep) for k,v in ec.items()})
    return {"overall_equal_domain_sample":scope(None),"by_domain":{d:scope(d) for d in DOMAINS}}
def collect(apin):
    need(not OUT.exists(),"Results already sealed")
    am=manifest(AMEND,apin);s=dec(member(AMEND,am,"summary.json"));p=dec(member(AMEND,am,"protocol.json"))
    oldpin=s["original_lock_manifest_sha256"]
    need(s["script_sha256"]==own() and s["protocol_sha256"]==sha(enc(p)) and p==protocol(oldpin) and
         s["native_key_values_decoded"]==0,"Amendment scope drift")
    om,_,ids=original(oldpin)
    raw={r:member(AMEND,am,r+"_original_private.json") for r in ("R1","R2")}
    a,na=parse_review(raw["R1"],"R1",ids);b,nb=parse_review(raw["R2"],"R2",ids)
    # This is the first stage to decode the sealed native keys.
    keys=dec(member(OLD,om,"native_keys_private.json"))
    need(set(keys)==set(ids),"Native key coverage mismatch")
    for q,k in keys.items():
        need((k["episode_id"],k["domain"])==ids[q] and k["native_key"] in LABELS,"Key/episode binding mismatch")
    result=metrics(keys,a["responses"],b["responses"])
    summary=dict(status="step52b2c_mixed_quality_descriptive_complete_not_dual_human",script_sha256=own(),
        protocol_sha256=sha(enc(p)),amendment_manifest_sha256=apin,original_lock_manifest_sha256=oldpin,
        original_review_sha256=RAW_SHA,human_self_attested_reviewers=1,model_assisted_reviewers=1,
        human_decisions=Q,model_decisions=Q,human_nonblank_evidence=na,model_nonblank_evidence=nb,
        native_key_values_decoded=Q,all_selected_episodes_retained=N,all_selected_episodes_quarantined=N,
        results=result,model_visual_access_status="HTML supplied by user; actual decoded image inspection unverified",
        historical_model_calls_known=False,source_quality_gate_evaluated=False,source_quality_gate_passed=False,**FLAGS)
    pin=seal(OUT,{"summary.json":enc(summary),"protocol.json":enc(p)})
    pr({**summary,"collect_manifest_sha256":pin})
def export(pin):
    m=manifest(OUT,pin);s=dec(member(OUT,m,"summary.json"));p=member(OUT,m,"protocol.json")
    need(s["script_sha256"]==own() and s["protocol_sha256"]==sha(p) and all(s[k]==v for k,v in FLAGS.items()),"Collect identity mismatch")
    files={"summary.json":enc({**s,"collect_manifest_sha256":pin}),"protocol.json":p}
    files["manifest.json"]=enc({k:sha(v) for k,v in files.items()})
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        for k,v in files.items():z.writestr(k,v)
    b=buf.getvalue()
    with zipfile.ZipFile(io.BytesIO(b)) as z:need(z.testzip() is None and set(z.namelist())==set(files),"ZIP guard")
    path=Path(str(OUT)+"_aggregate.zip");put(path,b)
    pr(dict(status="step52b2c_aggregate_export_complete",path=str(path),archive_sha256=sha(b),aggregate_manifest_sha256=sha(files["manifest.json"]),new_model_calls=0))
def self_test():
    keys={};a={};b={}
    for d in DOMAINS:
        for j in range(H):
            q=d+str(j);keys[q]=dict(domain=d,episode_id=d,native_key="A")
            a[q]=dict(decision="A",evidence="");b[q]=dict(decision="A",evidence="synthetic")
    b["map0"]["decision"]="ambiguous";a["web0"]["decision"]="B";b["web0"]["decision"]="B"
    m=metrics(keys,a,b)["overall_equal_domain_sample"]
    need(m["question_counts"]["R1_matches_native"]==11 and m["question_counts"]["R2_matches_native"]==10 and
         m["question_counts"]["both_same_alternative_letter"]==1 and m["question_counts"]["at_least_one_nonletter"]==1 and
         m["episode_counts"]["R1_all_four_match_native"]==2 and m["episode_counts"]["both_all_four_match_native"]==1,"Metric fixture")
    r1=enc(dict(schema="step52b2b-human-review-v1",role="R1",packet_sha256="x",reviewer_pseudonym="h",
         independent_human_attestation=True,complete=False,responses=a))
    r2=enc(dict(schema="step52b2b-model-review-v1",role="R2",packet_sha256="y",reviewer_pseudonym="m",model="test",
         provenance="model_assisted",independent_human_attestation=False,complete=True,responses=b))
    pins={"R1":"x","R2":"y"};hashes={"R1":sha(r1),"R2":sha(r2)}
    need(parse_review(r1,"R1",keys,pins,hashes,"test")[1]==0 and parse_review(r2,"R2",keys,pins,hashes,"test")[1]==12,"Review fixture")
    try:parse_review(r2,"R1",keys,pins,hashes,"test")
    except ValueError:pass
    else:raise ValueError("Role/hash guard")
    with tempfile.TemporaryDirectory() as t:
        d=Path(t)/"s";pin=seal(d,{"a":b"opaque"});need(manifest(d,pin)["a"]==sha(b"opaque"),"Seal replay")
        (d/"a").write_bytes(b"changed")
        try:manifest(d,pin)
        except ValueError:pass
        else:raise ValueError("Tamper guard")
    pr(dict(status="step52b2c_mixed_quality_self_test_passed",script_sha256=own(),synthetic_episodes=3,
        raw_record_provenance_guard=True,missing_evidence_retained=True,episode_accounting_guard=True,
        seal_tamper_guard=True,native_key_values_decoded=0,**FLAGS))
def main():
    a=argparse.ArgumentParser(description=__doc__);s=a.add_subparsers(dest="cmd",required=True);s.add_parser("self-test")
    for name in ("amend","collect","export"):
        p=s.add_parser(name);p.add_argument("--confirm-local-noncommercial-research",action="store_true")
        if name=="amend":
            p.add_argument("--lock-manifest",required=True);p.add_argument("--review-dir",required=True,type=Path)
            p.add_argument("--confirm-r2-html-input-no-native-key-or-r1",action="store_true")
            p.add_argument("--confirm-mixed-provenance-descriptive-only",action="store_true")
        elif name=="collect":p.add_argument("--amendment-manifest",required=True)
        else:p.add_argument("--collect-manifest",required=True)
    x=a.parse_args()
    if x.cmd=="self-test":self_test();return
    need(x.confirm_local_noncommercial_research and os.environ.get("HF_HUB_OFFLINE")=="1","Require offline local noncommercial research")
    if x.cmd=="amend":
        need(x.confirm_r2_html_input_no_native_key_or_r1 and x.confirm_mixed_provenance_descriptive_only,"Require provenance and scope confirmations")
        amend(x.lock_manifest,x.review_dir)
    elif x.cmd=="collect":collect(x.amendment_manifest)
    else:export(x.collect_manifest)
if __name__=="__main__":
    try:main()
    except (ValueError,OSError,KeyError,TypeError,zipfile.BadZipFile) as e:sys.exit("STEP52B2C STOPPED: "+(str(e) if isinstance(e,ValueError) and not isinstance(e,json.JSONDecodeError) else type(e).__name__))
