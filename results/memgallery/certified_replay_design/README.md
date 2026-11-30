# BAMO-Cert: finite-probe multi-budget regret certification

Research prototype, not an accepted paper claim. All three experiments use only the previously audited 552 training and 378 validation reward cells. The prepared independent test archive is not an input and was not opened. These are development results. No LLM inference or model fitting is required to reproduce them.

## Reproduction

Run in the existing `bamo-real` environment. Only Python and NumPy are required. The programs check the exact SHA-256 of both previous audit ZIPs and refuse to overwrite existing output directories.

```bash
cd ~/Documents/GitHub/BAMO
conda activate bamo-real
mkdir -p results/memgallery/certified_replay_design
unzip -o ~/Downloads/bamo_step27a_certified_regret_prototype.zip -d results/memgallery/certified_replay_design/

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python results/memgallery/certified_replay_design/evaluate_bamo_certified_replay.py --train-audit ~/Downloads/bamo_step26c4_structured_utility.zip --validation-audit ~/Downloads/bamo_step26c5_locked_structured_validation_audit.zip --output results/memgallery/certified_replay_development

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python results/memgallery/certified_replay_design/heldout_probe_replay.py --train-audit ~/Downloads/bamo_step26c4_structured_utility.zip --validation-audit ~/Downloads/bamo_step26c5_locked_structured_validation_audit.zip --output results/memgallery/certified_heldout_development
```

Optional probe-order sensitivity: use `probe_order_sensitivity.py` with the same two audit arguments and a new output directory.

## Scope and fixed choices

- 10 sessions, 9 scenarios, 178 candidate allocations, 930 cached reward cells, 52 questions. All are development data.
- The robust criterion uses the finite empirical query pool, with contamination radius rho = 0.5. This is a fixed exploratory assumption, not calibrated task uncertainty. The oracle diagnostic also reports rho = 0, 0.25, 1.
- Observed labels lie in {0, 0.5, 1}. Unobserved cells have the deterministic interval [0, 1]. Each acquisition reveals a single cached label. Repeated stochastic LLM output and labeling error are not modeled.
- Selection sees only the interval table, candidate costs/feasible sets, and a pre-existing lexical baseline for ties. True labels enter evaluation after the decision. At zero labels the decision equals the lexical baseline. Budget weights are exact byte interval widths divided by maximum candidate cost; sessions are averaged within scenario, then scenarios equally.
- Random, balanced and static budget-exposure methods use 20 seeds. Witness methods use stable tie breaking. The initial comparison contained random, balanced, single-budget and shared-budget methods. Budget-exposure and upper-only controls and the probe-order sensitivity were added after the initial development run; this is not a preregistered study.
- The single-budget control targets the widest byte interval and shares its acquired labels at evaluation across all budgets. The shared witness rule uses active upper comparisons at the incumbent and active lower comparisons of all tied optimistic minimizers. It is a heuristic acquisition rule, not a proven optimal sampler.
- At 50% and 75% acquisition, fractions are rounded up per session. A certificate gap of zero means optimality for the finite pool on positive-width budget intervals, not a zero absolute worst-case regret.

## Actual results

For rho = 0.5, the validation scenario-macro byte-weighted certificate gaps are:

| Method | 50% | 75% |
|---|---:|---:|
| Random cells | 0.595943 | 0.300736 |
| Balanced cells | 0.681364 | 0.515285 |
| Static budget exposure | 0.281330 | 0.055200 |
| Single-budget witness | 0.331751 | 0.220070 |
| Shared upper-only witness | 0.131418 | 0.019766 |
| Shared upper/lower witness | 0.129501 | 0.018376 |

At 75% acquisition, shared witness actual finite-pool robust regret is 0.084283, compared with robust oracle 0.080191 and zero-label lexical 0.154392. Excess regret is 0.004092. 95.98% of scenario-macro byte interval mass has a suboptimality certificate no larger than 0.05. Train certificate gap is zero at 75% under the same positive-width weighting. The upper-only control is nearly identical; independent contribution of the lower-witness term is not established.

The more important limitation is the leave-one-query-out analysis. Each benchmark question's complete reward column is withheld from selection, and other benchmark questions serve as proxy probes. The shared method at 75% / 100% support labels yields held-out validation regret 0.169708 / 0.146153 versus 0.105746 for the zero-label lexical policy. Even full support certification fails to guarantee performance on an unseen query. These are within-session proxy experiments, not deployment-ready history-generated probes or scenario-independent testing. In the full-support validation experiment, held-out query regret exceeds the support-only absolute certificate on 18.81% of scenario-macro byte interval mass. That is not a violation of the finite-probe theorem.

## Output

- `results/`: primary replay, oracle diagnostics, traces and summary.
- `order_sensitivity/`: five random permutations of anonymous probe order for the two witness policies.
- `heldout_replay/`: leave-one-query-out proxy replay; 10 seeds for random/ balanced, one deterministic shared policy. No held-out reward enters the corresponding acquisition or decision rule.
- `THEORY_AND_NEXT_STEPS.md`: finite-pool derivation, transfer limitation and prospective research design.

The exhaustive self-test checks 1,024 completion/radius cases for 2x2 binary reward matrices. Every real checkpoint also checks feasibility of the regret bounds, nonincreasing aggregate certificate gap and full-label convergence. The code does not perform new inference, test unseen scenarios, train a new policy, or prove that this combination is novel in the literature.
