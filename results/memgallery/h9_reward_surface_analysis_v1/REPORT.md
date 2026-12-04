# H9e — Allocation Reward Surface Analysis

- Status: `analysis_complete`
- Cells / probes: **153 / 13**
- Two-image / three-image probes: **11 / 2**
- Context certified: `false`

## 1. Target-state effect in the 114 new full-matrix cells

- D: n=38, mean reward=0.000000 (lower=0.000000, upper=0.000000)
- L: n=38, mean reward=0.552632 (lower=0.552632, upper=0.552632)
- M: n=38, mean reward=0.868421 (lower=0.868421, upper=0.868421)

## 2. Target vs non-target image marginal-effect range

- target: 13 image positions; mean D/L/M conditional-mean range=0.858974; median=1.000000
- non_target: 15 image positions; mean D/L/M conditional-mean range=0.105556; median=0.000000

## 3. Interaction incidence

- Probes with non-target dependence: **4/13**
- Probes with nonzero pairwise interaction RMS: **4/13**
- Probes with nonzero three-way interaction RMS: **1/13**
- Probe IDs: h9ep01__i001__p02, h9ep02__i003__p02, h9ep03__i002__p02, h9ep05__i002__p02

## 4. Budget efficiency

- Probes reaching conservative reward lower bound 1.0: **11/13**
- Among them, minimum cost <=25% of all-M cost: **9/11**
- Median minimum-cost / all-M-cost ratio: **0.099899**

## 5. Interpretation

- Target-image quality is the dominant observed main effect in this development cohort.
- Non-target-image dependence is sparse but nonzero; interaction-aware utility should be tested rather than assumed.
- Several probes achieve their best observed reward with a small fraction of the all-M memory cost, motivating budget-aware allocation.
- These are within-cohort descriptive results, not out-of-sample policy performance.

## 6. Limitations

- The 153 cells are repeated allocation conditions nested within 13 probes, not 153 independent samples.
- The analysis is descriptive and does not establish statistical generalization to unseen episodes.
- Reward scoring used a single model-assisted semantic reviewer.
- context_certified remains false; no context-certification or target-transfer claim is supported.
- The target-image position is inferred from the unique allocation position matching quality_state in every row of each probe.

- No inference was run by this analysis script.
