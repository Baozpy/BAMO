# H10b-A — Query-Blind Allocation & History-Context Identifiability Audit

- Status: `audit_complete`
- Data scope: H9 development only
- Model calls: 0
- Model fitting: none
- Context certification: false

## Cohort and unit of analysis

- Episodes: 5
- History rounds: 64
- Images in locked pool: 11
- Probe rows: 13
- Distinct probed image-history contexts: 8
- Contexts with both p01 and p02: 5

The independent history-context unit is `(episode, image_id)`, not the probe slot. p01 and p02 share the same pre-image history prefix.

## Probe-surface identifiability

- Paired contexts with different reward vectors: 4/5
- Paired contexts with different best-allocation sets: 4/5
- Strict order disagreements among jointly strict comparisons: 0
- Budget breakpoints with at least one common optimal action: 63/63

Different reward vectors do not automatically imply contradictory allocation rankings. The paired probe surfaces can differ in reward levels and tie structure while still sharing an optimal action at a given budget.

## Query-blind decision envelope

For each paired image context and observed byte budget, the audit computes:

- equal-slot expected-reward oracle;
- maximin reward oracle;
- minimax-regret oracle;
- intersection of per-probe optimal allocation sets.

The p01/p02 slots are not a calibrated sample from the user's future task distribution. Equal-slot averaging is therefore a diagnostic convention, not an estimate of the true future-task expectation. The robust envelope is finite-pool empirical evidence only.

## H10 policy evaluation

- alpha=0.01, additive, reward_lower: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=0.01, additive, reward_midpoint: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=0.01, pairwise, reward_lower: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=0.01, pairwise, reward_midpoint: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=0.01, target_only, reward_lower: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=0.01, target_only, reward_midpoint: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=0.1, additive, reward_lower: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=0.1, additive, reward_midpoint: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=0.1, pairwise, reward_lower: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=0.1, pairwise, reward_midpoint: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=0.1, target_only, reward_lower: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=0.1, target_only, reward_midpoint: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=1.0, additive, reward_lower: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=1.0, additive, reward_midpoint: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=1.0, pairwise, reward_lower: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=1.0, pairwise, reward_midpoint: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=1.0, target_only, reward_lower: common-optimal fraction=0.9524, mean equal-slot regret=0.023810
- alpha=1.0, target_only, reward_midpoint: common-optimal fraction=0.9524, mean equal-slot regret=0.023810

All H10 configurations select the same allocation across p01/p02 within each paired context-budget decision. The only non-common-optimal decisions are localized to the failure context listed in summary.json; inspect the row-level CSV for exact budgets and selected actions.

## Leakage and validity controls

- Context prefix ends immediately before the first image-bearing round.
- The image-bearing turn and every later turn are excluded.
- Probe question, reference answer, scoring key, and visual detail are not read.
- Reward is used only as an outcome for retrospective diagnostics, never as a feature.
- Validation/test dialogue files are not opened.
- No model fitting or inference is performed.

## Interpretation limits

- Only eight distinct probed image-history contexts are available.
- Five contexts have both p01 and p02; these are paired outcomes sharing one context.
- The two probe slots do not define a calibrated future-task distribution.
- The audit is retrospective on the H9 development reward surface.
- No target-transfer, online-policy, or generalization guarantee is established.

## Research implication

Do not fit a history-only predictor to the 13 probe rows as if they were independent. The next algorithmic step should define the query-blind objective explicitly—e.g. expected utility under a specified task distribution, maximin utility, or minimax regret over a calibrated task set—then collect independent development contexts and probe/task draws sufficient to estimate that objective.
