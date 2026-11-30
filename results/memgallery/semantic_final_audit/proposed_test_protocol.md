# Proposed Step 26D: prospective structured allocation evaluation

Status: proposal only. No test observations, questions, images, or rewards have
been accessed for this audit. No test decisions have been generated.

## Primary question

Does expanding the text allocation space from Recent/Full plus an empty
fallback to eight masks improve observed budget-constrained oracle utility in
previously untouched scenarios? This is a question about the allocation space,
not a claim that a learned policy is superior.

## Candidate family

Keep the original three-block construction: the newest ceil(T/2) rounds form
T3, and the remaining rounds are split by the existing deterministic code.
Use all eight text masks with no retained images. Additionally use the original
Recent/Full masks with singleton and all-image allocations, at the same locked
128-pixel JPEG fidelity. The legacy oracle uses the common subset with the
Recent/Full text masks and empty-text/no-image fallback. Compare both oracles
on the identical structured budget domain. Do not select episodes based on
model output, observed utility, or oracle gap.

## Evaluation and provenance

- Use the existing untouched scenario split and pre-reward scope-review rules.
  Retain all eligible sessions after review. Log all exclusions and flags.
- Fix original model digest, prompt protocol, cost definition and scoring
  rules before inference. No refitting using test rewards.
- Fix budget choices from history-only data before reward acquisition. Use
  the same candidate set and cost definition for all structured policies.
- Primary metric: difference between the two observed oracles integrated
  over the byte budget domain and normalized by maximum candidate cost,
  then averaged over sessions within scenario and equally over scenarios.
- Secondary: nontrivial breakpoint and low-budget oracle gains, individual
  scenario results, Pareto fronts, and preflagged-query sensitivity.
- Policy comparators: lexical coverage, text-first cost, recency, max bytes,
  visual-first, original unary, previously fixed adaptive and semantic
  coverage/semantic unary. The learned policies are diagnostic, not primary
  superiority claims. Freeze all fitted weights and semantic extraction
  prompts before accessing test rewards; record computation costs separately.
- Freeze the concrete configuration, hashes, candidate inventory, and policy
  decisions before scoring. Include both content storage and the limitations
  of excluded metadata/prompt/runtime costs.
- No test-based model selection, budget threshold changes, or sample
  selection. Report negative results and scenario-level uncertainty; budget
  points are correlated within each session and not independent samples.
- A positive oracle gap is not automatic evidence for any deployed algorithm.
  If an algorithmic paper is the goal, new independently scoped training and
  evaluation data will still be needed to establish an algorithmic advantage.
