# H10 — LOEO Utility Model Benchmark

- Status: `benchmark_complete`
- Cohort: **153 cells / 13 probes / 5 episodes**
- Models: **target_only, additive, pairwise**
- Split: **leave-one-episode-out (5 folds)**
- Ridge alpha sensitivity grid: **0.01, 0.1, 1.0**
- Primary training/evaluation label: `reward_lower`; `reward_midpoint` is sensitivity analysis
- Context certified: `false`

## Macro model comparison

| Alpha | Model | Label | MAE | RMSE | Regret AUC (lower) | Regret AUC (midpoint) |
|---:|---|---|---:|---:|---:|---:|
| 0.01 | target_only | reward_lower | 0.240381 | 0.314032 | 0.040362 | 0.040362 |
| 0.01 | target_only | reward_midpoint | 0.241228 | 0.314219 | 0.040362 | 0.040362 |
| 0.01 | additive | reward_lower | 0.245738 | 0.318141 | 0.040362 | 0.040362 |
| 0.01 | additive | reward_midpoint | 0.246810 | 0.318422 | 0.040362 | 0.040362 |
| 0.01 | pairwise | reward_lower | 0.241976 | 0.320556 | 0.040362 | 0.040362 |
| 0.01 | pairwise | reward_midpoint | 0.242097 | 0.321027 | 0.040362 | 0.040362 |
| 0.1 | target_only | reward_lower | 0.271448 | 0.320200 | 0.040362 | 0.040362 |
| 0.1 | target_only | reward_midpoint | 0.272837 | 0.320544 | 0.040362 | 0.040362 |
| 0.1 | additive | reward_lower | 0.274972 | 0.324043 | 0.040362 | 0.040362 |
| 0.1 | additive | reward_midpoint | 0.276309 | 0.324498 | 0.040362 | 0.040362 |
| 0.1 | pairwise | reward_lower | 0.266323 | 0.323691 | 0.040362 | 0.040362 |
| 0.1 | pairwise | reward_midpoint | 0.267567 | 0.324325 | 0.040362 | 0.040362 |
| 1 | target_only | reward_lower | 0.371277 | 0.388896 | 0.040362 | 0.040362 |
| 1 | target_only | reward_midpoint | 0.373606 | 0.389764 | 0.040362 | 0.040362 |
| 1 | additive | reward_lower | 0.373218 | 0.390677 | 0.040362 | 0.040362 |
| 1 | additive | reward_midpoint | 0.375612 | 0.391597 | 0.040362 | 0.040362 |
| 1 | pairwise | reward_lower | 0.355018 | 0.375259 | 0.040362 | 0.040362 |
| 1 | pairwise | reward_midpoint | 0.357426 | 0.376257 | 0.040362 | 0.040362 |

## Held-out policy failure cases

- h9ep05 / h9ep05__i002__p02: non-zero conservative regret AUC; range across models/alphas **0.605429–0.605429**

## Model decision agreement

- alpha=0.01: different selected allocations in **0/153** held-out budget decisions
- alpha=0.1: different selected allocations in **0/153** held-out budget decisions
- alpha=1.0: different selected allocations in **0/153** held-out budget decisions

## Interpretation guardrails

- Compare models by episode-macro LOEO metrics; do not treat allocation cells as independent samples.
- The pairwise model captures target-context interactions only. Context-context terms are not in the primary model.
- Three-way effects are descriptive only: the two three-image probes both come from one episode, so LOEO cannot validate a three-way model on unseen episodes.
- Compare results across the fixed ridge-alpha sensitivity grid; do not select alpha based on these same five held-out episodes.
- A lower LOEO error or regret is development evidence, not a target-transfer guarantee or proof of policy generalization.
- If pairwise does not consistently improve over additive across held-out episodes, do not advance directly to H9f acquisition; first diagnose whether more independent interaction probes are needed.

## Limitations

- The 153 allocation cells are repeated conditions nested within 13 probes and five episodes, not independent samples.
- Leave-one-episode-out provides only five development folds; uncertainty is high.
- The benchmark is retrospective on the H9 development reward surface and is not a prospective online policy evaluation.
- The models use only allocation-state structure and target position; no probe text, image embeddings, or semantic history features are used.
- The primary pairwise model includes target-context interactions, not context-context interactions.
- Three-way terms are reported descriptively only and are not fitted.
- The reward labels come from one model-assisted semantic reviewer; no independent human adjudication is available here.
- context_certified remains false; no target-transfer or validation/test claim is supported.

- No model inference or source-dialogue access was performed.
