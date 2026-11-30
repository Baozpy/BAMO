"""Post-hoc audit of a locked BAMO evaluation; does not fit or change models."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def run(source, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as z:
        def read(name):
            matches = [n for n in z.namelist() if n.rsplit("/", 1)[-1] == name]
            if len(matches) != 1:
                raise ValueError(f"Expected one {name}: {matches}")
            return z.read(matches[0])
        import io
        d = pd.read_csv(io.BytesIO(read("test_decisions.csv")))
        p = pd.read_csv(io.BytesIO(read("test_predictions.csv")))
        summary = pd.read_csv(io.BytesIO(read("test_summary.csv")))
        lock_bytes = read("model_lock.json")
        lock = json.loads(lock_bytes)
        prov = json.loads(read("test_provenance.json"))
    digest = hashlib.sha256(lock_bytes).hexdigest()
    if digest != prov["lock_sha256"]:
        raise ValueError("Model lock hash mismatch")
    model = lock["selected_learned_method"]
    if model != prov["selected_learned_method"]:
        raise ValueError("Selected model mismatch")
    baseline = "mention_salience"
    global_model = "global_pairwise"
    p["key"] = p.text.astype(str) + ":" + p.allocation
    assert not d.duplicated(["scenario", "episode_id", "budget_fraction", "method"]).any()
    assert not p.duplicated(["scenario", "episode_id", "method", "key"]).any()
    # Verify each logged decision against its feasible utility table, including
    # the expectation of the uniform policy rather than treating it as an action.
    for (scenario, episode), ds in d.groupby(["scenario", "episode_id"]):
        ps = p[(p.scenario == scenario) & (p.episode_id == episode)]
        ref = ps[ps.method == model].set_index("key")
        assert len(ref) == 16
        for _, g in ps.groupby("method"):
            g = g.set_index("key").loc[ref.index]
            assert np.allclose(g[["utility", "cost"]], ref[["utility", "cost"]])
        for r in ds.itertuples():
            f = ref[ref.cost <= r.budget]
            assert len(f) == r.feasible
            assert np.isclose(f.utility.max(), r.oracle_utility)
            assert np.isclose(r.oracle_utility-r.utility, r.regret)
            if r.method == "uniform_feasible":
                assert np.isclose(f.utility.mean(), r.utility)
                assert np.isclose(f.cost.mean(), r.used_bytes)
            else:
                assert r.selected in f.index
                assert np.isclose(f.loc[r.selected, "utility"], r.utility)
                assert np.isclose(f.loc[r.selected, "cost"], r.used_bytes)
                if r.method in ps.method.values:
                    mp = ps[(ps.method == r.method) & (ps.cost <= r.budget)]
                    assert np.isclose(mp[mp.key == r.selected].prediction.iloc[0], mp.prediction.max())
    for r in summary.itertuples():
        ss = d[(d.scenario == r.scenario) & (d.method == r.method)]
        assert len(ss) == r.decisions
        assert np.isclose(ss.regret.mean(), r.regret)
        assert np.isclose(ss.utility.mean(), r.utility)
    a = d[d.scenario == "all"]
    b = p[p.scenario == "all"]
    q = b[b.method == model].copy()
    rows = []
    for r in a[a.method == model].itertuples():
        f = q[(q.episode_id == r.episode_id) & (q.cost <= r.budget)]
        sel = f[f.key == r.selected].iloc[0]
        opt = f[f.utility == f.utility.max()]
        same = f[f.text == sel.text]
        samecount = same[same.allocation.str.count("L") == sel.allocation.count("L")]
        sr = a[(a.episode_id == r.episode_id) & (a.budget_fraction == r.budget_fraction) & (a.method == baseline)].iloc[0]
        gr = a[(a.episode_id == r.episode_id) & (a.budget_fraction == r.budget_fraction) & (a.method == global_model)].iloc[0]
        losses = [f.utility.max()-same.utility.max(),
                  same.utility.max()-samecount.utility.max(),
                  samecount.utility.max()-sel.utility]
        assert np.isclose(sum(losses), r.regret)
        rho = spearmanr(f.utility, f.prediction).statistic if f.utility.nunique()>1 and f.prediction.nunique()>1 else np.nan
        rows.append(dict(episode_id=r.episode_id, budget_fraction=r.budget_fraction,
                         budget=r.budget, feasible_count=len(f), selected=r.selected,
                         selected_cost=sel.cost, selected_utility=sel.utility,
                         selected_prediction=sel.prediction, oracle_utility=f.utility.max(),
                         oracle_allocations=";".join(opt.key), regret=r.regret,
                         modality_loss=losses[0], count_loss=losses[1], identity_loss=losses[2],
                         oracle_prediction_gap=sel.prediction-opt.prediction.max(),
                         top2_margin=sel.prediction-f[f.key!=sel.key].prediction.max(),
                         spearman=rho, salience_selected=sr.selected, salience_utility=sr.utility,
                         salience_cost=sr.used_bytes, salience_regret=sr.regret,
                         global_selected=gr.selected, global_regret=gr.regret))
    audit = pd.DataFrame(rows)
    audit.to_csv(output/"decision_breakdown.csv", index=False)
    audit[audit.regret>0].to_csv(output/"failed_decisions.csv", index=False)
    for group, filename in [("episode_id","episode_regret.csv"),("budget_fraction","budget_regret.csv")]:
        a.groupby([group,"method"])[["regret","utility"]].mean().reset_index().to_csv(output/filename,index=False)
    rankings = []
    for (ep, method), g in b.groupby(["episode_id","method"]):
        rankings.append(dict(episode_id=ep, method=method, spearman=spearmanr(g.utility,g.prediction).statistic))
    pd.DataFrame(rankings).to_csv(output/"ranking_correlations.csv",index=False)
    wide = a[a.method!="uniform_feasible"].pivot(index=["episode_id","budget_fraction"],columns="method",values="selected")
    wide.to_csv(output/"policy_selections.csv")
    # Fixed-policy sensitivity: perturb one aggregate reward cell by one
    # 0.25 step, recompute the oracle, and hold all actions unchanged.
    det = a[a.method!="uniform_feasible"]
    perturbations = []
    for ep, key, u in q[["episode_id","key","utility"]].itertuples(index=False,name=None):
        for delta in (-0.25,0.25):
            if not 0<=u+delta<=1:
                continue
            rr = det.copy()
            rr.loc[(rr.episode_id==ep)&(rr.selected==key),"utility"] += delta
            fq = q[q.episode_id==ep].copy()
            fq.loc[fq.key==key,"utility"] += delta
            for budget in rr.loc[rr.episode_id==ep,"budget"].unique():
                rr.loc[(rr.episode_id==ep)&(rr.budget==budget),"oracle_utility"] = fq[fq.cost<=budget].utility.max()
            vals = (rr.oracle_utility-rr.utility).groupby(rr.method).mean()
            perturbations.append(dict(episode_id=ep,allocation=key,original_utility=u,delta=delta,
                dense_regret=vals[model],salience_regret=vals[baseline],global_regret=vals[global_model],
                dense_minus_salience=vals[model]-vals[baseline],
                global_minus_salience=vals[global_model]-vals[baseline]))
    perturb = pd.DataFrame(perturbations)
    perturb.to_csv(output/"single_cell_sensitivity.csv",index=False)
    result = dict(lock_sha256=digest, selected=model, verified_decisions=len(d),
                  primary_decisions=len(audit), failed=int((audit.regret>0).sum()),
                  mean_regret=float(audit.regret.mean()),
                  decomposition=audit[["modality_loss","count_loss","identity_loss"]].mean().to_dict(),
                  salience_headroom_cases=int((audit.salience_regret>0).sum()),
                  perturbations=len(perturb),
                  dense_minus_salience_range=[float(perturb.dense_minus_salience.min()),float(perturb.dense_minus_salience.max())],
                  caveat="Post-hoc, descriptive; no raw-image review; one-cell sensitivity is not joint annotation uncertainty.")
    (output/"audit_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-zip",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    run(args.audit_zip,args.output)
